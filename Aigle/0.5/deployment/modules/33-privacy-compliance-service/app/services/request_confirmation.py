"""PRIV-X2: email confirmation of a self-submitted erasure or export.

A user's own erasure (GDPR Art. 17) or export (Art. 20) is the first thing a
stolen login would be used for, so it waits for a second factor: a link sent
to the account's email. The job is created PENDING_CONFIRMATION and nothing
runs until the link is used; unused for confirmation_ttl_hours (24h) it
becomes EXPIRED.

The token is ``<type>.<job_id>.<expiry>.<nonce>.<HMAC-SHA256 signature>``,
signed with GD_CONFIRMATION_SECRET. Only its SHA-256 is stored
(confirmation_token), and it is cleared when used or expired, so each link
works once.

Requests made by someone else (a gdpr-admin acting for the user) are not
confirmed by email: they need the role and are recorded with requested_by.
A request from a CCPA authorized agent is, once a gdpr-admin approved it:
the data subject gets the link (services/authorized_agent.py), unless the
admin recorded a power of attorney.
Confirmation is off, and requests run at once as before, while GD_SMTP_HOST
or GD_CONFIRMATION_SECRET is unset, or the user has no email address -- an
erasure or export the user can never confirm would take the right away.
Not so for an authorized agent's request: the subject's confirmation is what
stops a forged authorization, so without it the approval is refused
(AGENT_UNCONFIRMABLE) unless the admin recorded a power of attorney.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from typing import Any

import aiosmtplib
import asyncpg

from app.core.config import settings
from app.models.job import JobStatus, JobType

logger = logging.getLogger("privacy_compliance.confirmation")

# Applied at start-up (idempotent); 03-database's 012_gdpr_request_verification.sql
# carries the same for existing databases.
REQUEST_CONFIRMATION_DDL = """
ALTER TABLE gdpr_erasure_jobs ADD COLUMN IF NOT EXISTS confirmation_token      TEXT;
ALTER TABLE gdpr_erasure_jobs ADD COLUMN IF NOT EXISTS confirmation_expires_at TIMESTAMPTZ;
ALTER TABLE gdpr_erasure_jobs ADD COLUMN IF NOT EXISTS confirmed_at            TIMESTAMPTZ;
ALTER TABLE gdpr_erasure_jobs ADD COLUMN IF NOT EXISTS agent_id                VARCHAR(255);
"""

CONFIRMABLE = (JobType.ERASURE.value, JobType.EXPORT.value)

_SUBJECT = {
    JobType.ERASURE.value: "Confirm the deletion of your RAPTOR account and data",
    JobType.EXPORT.value: "Confirm the export of your RAPTOR data",
}
_WHAT = {
    JobType.ERASURE.value: "delete your account and all your personal data. This cannot be undone",
    JobType.EXPORT.value: "prepare a download of all your personal data",
}


class ConfirmationError(Exception):
    """A confirmation that can't be used -- carries the HTTP status to answer with."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


# 409 detail when an authorized agent's approved request can't be confirmed by the subject.
AGENT_UNCONFIRMABLE = {
    "error": "confirmation_unavailable",
    "message": "The data subject can't be sent a confirmation email (GD_SMTP_HOST or GD_CONFIRMATION_SECRET "
               "not set, or the account has no email address). Set up email, or approve with "
               "power_of_attorney once you have checked one; the request is still waiting.",
}


class EmailNotSent(Exception):
    """The confirmation email could not be sent; the request is not kept waiting."""


@dataclass(frozen=True)
class Confirmed:
    job_id: str
    job_type: str
    user_id: str
    confirmed_at: datetime


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _sign(payload: str) -> str:
    digest = hmac.new(settings.confirmation_secret.encode(), payload.encode(), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode()


def make_token(job_type: str, job_id: str, expires_at: datetime) -> str:
    payload = f"{job_type}.{job_id}.{int(expires_at.timestamp())}.{secrets.token_urlsafe(16)}"
    return f"{payload}.{_sign(payload)}"


def read_token(token: str) -> tuple[str, str, datetime] | None:
    """(job type, job id, expiry) of a token this service signed, or None."""
    parts = token.split(".")
    if len(parts) != 5 or not settings.confirmation_secret:
        return None
    payload, signature = ".".join(parts[:4]), parts[4]
    if not hmac.compare_digest(_sign(payload), signature):
        return None
    job_type, job_id, expiry = parts[0], parts[1], parts[2]
    if job_type not in CONFIRMABLE or not expiry.isdigit():
        return None
    return job_type, job_id, datetime.fromtimestamp(int(expiry), tz=timezone.utc)


def confirm_url(base_url: str, job_type: str, token: str) -> str:
    return f"{base_url.rstrip('/')}/api/{settings.api_version}/gdpr/{job_type}/confirm/{token}"


Sender = Callable[[EmailMessage], Awaitable[Any]]


async def _smtp_send(msg: EmailMessage) -> None:
    await aiosmtplib.send(
        msg, hostname=settings.smtp_host, port=settings.smtp_port, start_tls=True,
        username=settings.smtp_user or None, password=settings.smtp_password or None, timeout=30,
    )


class RequestConfirmation:
    def __init__(self, pool: asyncpg.Pool, user_email: Callable[[str], Awaitable[str | None]],
                 send: Sender = _smtp_send) -> None:
        self.pool = pool
        self.user_email = user_email
        self.send = send

    @staticmethod
    def missing_settings() -> list[str]:
        return [name for name, value in (("GD_SMTP_HOST", settings.smtp_host),
                                         ("GD_CONFIRMATION_SECRET", settings.confirmation_secret)) if not value]

    async def needed(self, user_id: str, requested_by: str, base_url: str | None,
                     *, agent: bool = False) -> str | None:
        """The email to confirm with, or None when the request runs at once:
        made by someone else (an admin; not an authorized agent), confirmation
        not configured, or no address to send to."""
        if requested_by != user_id and not agent:
            return None
        # An agent's request is refused, not run, without one (AGENT_UNCONFIRMABLE).
        runs = "an authorized agent's request is refused" if agent else "request runs"
        missing = self.missing_settings()
        if missing:
            logger.warning("%s not set: %s without email confirmation", " and ".join(missing), runs)
            return None
        if not base_url:
            logger.warning("no public gateway URL from Module 13: %s without email confirmation", runs)
            return None
        email = await self.user_email(user_id)
        if not email:
            logger.warning("user has no email address: %s without email confirmation", runs)
            return None
        return email

    async def send_link(self, job_type: str, job_id: str, email: str, base_url: str,
                        *, agent: bool = False) -> datetime:
        """Store a fresh token for the job (any earlier link stops working) and
        email it. Returns when the link expires. EmailNotSent if it can't be sent."""
        expires_at = datetime.now(timezone.utc).replace(microsecond=0) + timedelta(hours=settings.confirmation_ttl_hours)
        token = make_token(job_type, job_id, expires_at)
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE gdpr_erasure_jobs SET status = $2, confirmation_token = $3, confirmation_expires_at = $4 "
                "WHERE job_id = $1",
                job_id, JobStatus.PENDING_CONFIRMATION.value, token_hash(token), expires_at,
            )
        msg = EmailMessage()
        msg["From"] = settings.smtp_from or settings.smtp_user
        msg["To"] = email
        msg["Subject"] = f"[RAPTOR] {_SUBJECT[job_type]}"
        if agent:
            who = "Someone who says you authorized them to act for you (an authorized agent) asked us"
            not_you = "If you didn't authorize anyone to do this, don't open the link: nothing happens without it.\n"
        else:
            who = "Someone signed in to your RAPTOR account asked"
            not_you = ("If this wasn't you, don't open the link: nothing happens without it. "
                       "Change your password, because someone else may be able to sign in as you.\n")
        msg.set_content(
            f"{who} to {_WHAT[job_type]}.\n\n"
            f"To confirm, open this link and press the confirm button:\n\n"
            f"{confirm_url(base_url, job_type, token)}\n\n"
            f"The link works once, until {expires_at:%Y-%m-%d %H:%M} UTC. Request id: {job_id}\n\n"
            f"{not_you}"
        )
        try:
            await self.send(msg)
        except Exception as exc:  # aiosmtplib: SMTP errors, OSError, timeouts -- all mean "not sent"
            logger.error("confirmation email for job=%s not sent: %s", job_id, exc)
            await self._close(job_id, "confirmation email could not be sent")
            raise EmailNotSent(str(exc)) from exc
        return expires_at

    async def supersede(self, user_id: str, job_type: str, keep: str | None = None) -> None:
        """Expire the user's other links of this type: one request waits at a time,
        and a request started some other way (an admin's) replaces it."""
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE gdpr_erasure_jobs SET status = $3, confirmation_token = NULL, "
                "notes = 'superseded by a later request' "
                "WHERE user_id = $1 AND type = $2 AND status = $4 AND job_id::text IS DISTINCT FROM $5",
                user_id, job_type, JobStatus.EXPIRED.value, JobStatus.PENDING_CONFIRMATION.value, keep,
            )

    async def confirm(self, job_type: str, token: str) -> Confirmed:
        """Use a link: the job leaves PENDING_CONFIRMATION (the caller starts it).
        404 for a token this service didn't sign or a job of another type,
        410 once expired, 409 when already used or replaced."""
        read = read_token(token)
        if read is None or read[0] != job_type:
            raise ConfirmationError(404, "Unknown confirmation link")
        _, job_id, expires_at = read
        now = datetime.now(timezone.utc)
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "UPDATE gdpr_erasure_jobs SET status = $3, confirmation_token = NULL, confirmed_at = $4 "
                "WHERE job_id::text = $1 AND type = $2 AND status = $5 AND confirmation_token = $6 "
                "AND confirmation_expires_at > $4 RETURNING user_id",
                job_id, job_type, JobStatus.PENDING.value, now, JobStatus.PENDING_CONFIRMATION.value,
                token_hash(token),
            )
            if row is not None:
                return Confirmed(job_id=job_id, job_type=job_type, user_id=row["user_id"], confirmed_at=now)
            # Why it failed is the job's to say: its own expiry, or an expiry
            # the hourly sweep already applied (the token's copy may differ).
            job = await conn.fetchrow(
                "SELECT status, confirmation_expires_at, confirmed_at FROM gdpr_erasure_jobs "
                "WHERE job_id::text = $1 AND type = $2",
                job_id, job_type,
            )
        if job is None:
            raise ConfirmationError(404, "Unknown confirmation link")
        timed_out = job["status"] == JobStatus.PENDING_CONFIRMATION.value and (
            job["confirmation_expires_at"] is None or job["confirmation_expires_at"] <= now)
        if timed_out or (job["status"] == JobStatus.EXPIRED.value and job["confirmed_at"] is None
                         and expires_at <= now):
            await self.expire_stale()
            raise ConfirmationError(410, "This confirmation link has expired; submit the request again")
        raise ConfirmationError(409, "This confirmation link was already used or replaced by a newer one")

    async def expire_stale(self) -> int:
        """Every link past its expiry: the job becomes EXPIRED. Run hourly."""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "UPDATE gdpr_erasure_jobs SET status = $1, confirmation_token = NULL, "
                "notes = 'not confirmed in time' "
                "WHERE status = $2 AND confirmation_expires_at <= $3 RETURNING job_id",
                JobStatus.EXPIRED.value, JobStatus.PENDING_CONFIRMATION.value, datetime.now(timezone.utc),
            )
        if rows:
            logger.info("%d unconfirmed erasure/export request(s) expired", len(rows))
        return len(rows)

    async def _close(self, job_id: str, why: str) -> None:
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE gdpr_erasure_jobs SET status = $2, confirmation_token = NULL, notes = $3 WHERE job_id = $1",
                job_id, JobStatus.EXPIRED.value, why,
            )


async def keycloak_email(consent_store: Any, user_id: str) -> str | None:
    user = await consent_store.get_user(user_id)
    return (user.get("email") or "").strip() or None
