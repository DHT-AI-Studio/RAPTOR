"""PRIV-X2: CCPA authorized-agent requests.

AuthorizedAgentService and the routes run for real against in-memory tables
(gdpr_authorized_agent_requests here, gdpr_erasure_jobs from
test_request_confirmation's fakes), with fake Keycloak lookup, SeaweedFS and SMTP."""
from __future__ import annotations

import base64
import hashlib
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from app.core.config import settings
from app.routers import authorized_agent as agent_router
from app.routers import erasure as erasure_router
from app.routers import export as export_router
from app.services import authorized_agent as aa
from app.services.authorized_agent import AUTHORIZED_AGENT_DDL, AuthorizedAgentService
from app.services.request_confirmation import (
    REQUEST_CONFIRMATION_DDL,
    RequestConfirmation,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient
from test_request_confirmation import BASE, TOKEN, _Conn, _Mailbox, _Orchestrator, _Pool

AGENT, ADMIN, OTHER_ADMIN = "agent-1", "admin-1", "admin-2"
SUBJECT_ID, SUBJECT_EMAIL = "subject-1", "carol@example.com"
PDF = b"%PDF-1.7\n% signed authorization\n%%EOF\n"
INIT_SQL = Path(__file__).resolve().parents[3] / "03-database" / "init" / "postgresql"


# ── Fakes ───────────────────────────────────────────────────────────────────

class _AgentConn(_Conn):
    """gdpr_erasure_jobs from _Conn, plus gdpr_authorized_agent_requests."""

    def __init__(self, pool):
        super().__init__(pool.jobs)
        self.pool = pool

    @property
    def rows(self) -> dict[str, dict]:
        return self.pool.requests

    async def fetchrow(self, sql, *a):
        if sql.startswith("INSERT INTO gdpr_authorized_agent_requests"):
            if self.pool.fail_insert:
                raise OSError("database down")
            cols = ("id", "agent_id", "subject_email", "subject_user_id", "request_type", "status",
                    "document_key", "document_sha256", "document_bytes", "submitted_at", "review_due_at")
            row = dict(zip(cols, a), reviewed_at=None, reviewed_by=None, review_note=None,
                       power_of_attorney=False, job_id=None)
            self.rows[row["id"]] = row
            return row
        if sql.startswith("SELECT * FROM gdpr_authorized_agent_requests WHERE id::text = $1"):
            return self.rows.get(a[0])
        if sql.startswith("UPDATE gdpr_authorized_agent_requests SET status = $2, reviewed_at"):   # claim
            row = self.rows.get(a[0])
            if (row and row["status"] == a[6] and row["agent_id"] != a[3]
                    and (row["subject_user_id"] is not None or a[1] != "approved")):
                row.update(status=a[1], reviewed_at=a[2], reviewed_by=a[3], review_note=a[4], power_of_attorney=a[5])
                return row
            return None
        if sql.startswith("UPDATE gdpr_authorized_agent_requests SET job_id"):
            self.rows[a[0]]["job_id"] = a[1]
            return self.rows[a[0]]
        return await super().fetchrow(sql, *a)

    async def fetch(self, sql, *a):
        rows = list(self.rows.values())
        if sql.startswith("SELECT id, request_type, review_due_at"):                                # overdue
            now = datetime.now(timezone.utc)
            return sorted((r for r in rows if r["status"] == a[0] and r["review_due_at"] < now),
                          key=lambda r: r["review_due_at"])
        if "WHERE agent_id = $1" in sql:
            return sorted((r for r in rows if r["agent_id"] == a[0]), key=lambda r: r["submitted_at"],
                          reverse=True)[: a[1]]
        if "ORDER BY review_due_at" in sql:
            return sorted((r for r in rows if r["status"] == a[0]), key=lambda r: r["review_due_at"])[: a[1]]
        if "ORDER BY reviewed_at DESC" in sql:
            return [r for r in rows if r["status"] == a[0]][: a[1]]
        if "ORDER BY submitted_at DESC LIMIT $1" in sql:
            return rows[: a[0]]
        if sql.startswith("SELECT id, document_key"):                                               # purge
            cutoff = datetime.now(timezone.utc) - timedelta(days=a[0])
            return [{"id": r["id"], "document_key": r["document_key"]} for r in rows if r["submitted_at"] < cutoff]
        return await super().fetch(sql, *a)

    async def fetchval(self, sql, *a):
        now = datetime.now(timezone.utc)
        return sum(1 for r in self.rows.values() if r["status"] == a[0] and r["review_due_at"] < now)

    async def execute(self, sql, *a):
        if sql.startswith("UPDATE gdpr_authorized_agent_requests SET status = $2, reviewed_at = NULL"):  # release
            row = self.rows[a[0]]
            if row["job_id"] is None:
                row.update(status=a[1], reviewed_at=None, reviewed_by=None, review_note=None,
                           power_of_attorney=False)
            return
        if sql.startswith("DELETE FROM gdpr_authorized_agent_requests"):
            self.rows.pop(a[0])
            return
        await super().execute(sql, *a)


class _AgentPool(_Pool):
    def __init__(self):
        super().__init__()
        self.requests: dict[str, dict] = {}
        self.fail_insert = False

    def acquire(self):
        pool = self

        class _Ctx:
            async def __aenter__(self):
                return _AgentConn(pool)

            async def __aexit__(self, *exc):
                return False

        return _Ctx()


class _Documents:
    def __init__(self):
        self.objects: dict[str, bytes] = {}
        self.fail_put = self.fail_delete = False

    async def put(self, key, data):
        if self.fail_put:
            raise OSError("seaweedfs down")
        self.objects[key] = data

    async def get(self, key):
        return self.objects[key]

    async def delete(self, key):
        if self.fail_delete:
            raise OSError("seaweedfs down")
        self.objects.pop(key, None)


@pytest.fixture
def env(monkeypatch):
    monkeypatch.setattr(settings, "smtp_host", "smtp.example.com")
    monkeypatch.setattr(settings, "confirmation_secret", "s3cret-for-tests")
    pool, mail, docs = _AgentPool(), _Mailbox(), _Documents()
    accounts = {SUBJECT_EMAIL: SUBJECT_ID, "agent@example.com": AGENT}
    emails = {v: k for k, v in accounts.items()}
    keycloak = {"down": False}

    async def find_user(email):
        if keycloak["down"]:
            from keycloak.exceptions import KeycloakConnectionError
            raise KeycloakConnectionError("down")
        return accounts.get(email.lower())

    async def email_of(user_id):
        return emails.get(user_id)

    app = FastAPI()
    for r in (erasure_router.router, export_router.router, agent_router.router):
        app.include_router(r)
    app.state.orchestrator = _Orchestrator(pool, "erasure")
    app.state.export_orchestrator = _Orchestrator(pool, "export")
    app.state.request_confirmation = RequestConfirmation(pool=pool, user_email=email_of, send=mail)
    app.state.authorized_agent_service = AuthorizedAgentService(pool=pool, find_user=find_user, documents=docs,
                                                                user_email=email_of, send=mail)
    app.state.background_tasks = set()
    started: list[str] = []
    monkeypatch.setattr(erasure_router, "start_erasure", lambda _app, job_id: started.append(job_id))

    async def no_hold(_pool, _user):
        return None

    monkeypatch.setattr(erasure_router, "active_hold", no_hold)

    class Env:
        pass

    e = Env()
    e.client, e.pool, e.mail, e.docs, e.started, e.keycloak = TestClient(app), pool, mail, docs, started, keycloak
    e.emails = emails
    return e


def _submit(client, email=SUBJECT_EMAIL, kind="erasure", pdf=PDF, agent=AGENT):
    return client.post("/authorized-agent", headers={**TOKEN, "X-User-ID": agent},
                       json={"subject_email": email, "request_type": kind,
                             "document_base64": base64.b64encode(pdf).decode()})


def _review(client, request_id, action="approve", admin=ADMIN, **body):
    if action == "reject":
        body.setdefault("note", "signature does not match")
    return client.post(f"/admin/authorized-agents/{request_id}/{action}",
                       headers={**TOKEN, "X-Requested-By": admin, "X-Public-Base-URL": BASE}, json=body)


def _to(mail, address):
    return [m for m in mail.sent if m["To"] == address]


def _token(msg):
    line = next(line for line in msg.get_content().splitlines() if "/confirm/" in line)
    return line.strip().rsplit("/", 1)[1]


def _admin_list(client, status="pending_review"):
    return client.get("/admin/authorized-agents", params={"status": status}, headers=TOKEN).json()["requests"]


# ── Submitting ──────────────────────────────────────────────────────────────

def test_an_agent_request_waits_for_review_and_keeps_the_pdf(env):
    r = _submit(env.client)
    assert r.status_code == 202
    body = r.json()
    assert body["status"] == "pending_review" and body["job_id"] is None
    assert "subject_found" not in body and "subject_user_id" not in body
    row = env.pool.requests[body["request_id"]]
    assert env.docs.objects[row["document_key"]] == PDF
    assert row["document_sha256"] == hashlib.sha256(PDF).hexdigest() and row["document_bytes"] == len(PDF)
    assert row["subject_user_id"] == SUBJECT_ID
    assert env.pool.jobs == {} and env.mail.sent == []                          # nothing runs before review


def test_an_unknown_email_gets_the_same_answer(env):
    known, unknown = _submit(env.client).json(), _submit(env.client, email="nobody@example.com").json()
    assert known.keys() == unknown.keys() and unknown["status"] == "pending_review"
    (row,) = [r for r in _admin_list(env.client) if r["request_id"] == unknown["request_id"]]
    assert row["subject_found"] is False                                        # only the admin sees it


@pytest.mark.parametrize(("pdf", "email", "code"), [
    (b"not a pdf at all", SUBJECT_EMAIL, 400),
    (PDF, "not-an-email", 400),
    (PDF, "agent@example.com", 400),                                            # the agent's own account
])
def test_bad_requests_are_refused_and_nothing_is_stored(env, pdf, email, code):
    assert _submit(env.client, email=email, pdf=pdf).status_code == code
    assert env.pool.requests == {} and env.docs.objects == {}


def test_a_document_over_the_limit_is_413(env, monkeypatch):
    monkeypatch.setattr(settings, "agent_document_max_bytes", 64)
    assert _submit(env.client, pdf=PDF + b"x" * 64).status_code == 413
    assert _submit(env.client, pdf=PDF[:64]).status_code == 202


def test_bad_base64_is_400(env):
    r = env.client.post("/authorized-agent", headers={**TOKEN, "X-User-ID": AGENT},
                        json={"subject_email": SUBJECT_EMAIL, "request_type": "export", "document_base64": "%%%"})
    assert r.status_code == 400


def test_only_erasure_and_export_can_be_asked_for(env):
    r = env.client.post("/authorized-agent", headers={**TOKEN, "X-User-ID": AGENT},
                        json={"subject_email": SUBJECT_EMAIL, "request_type": "dsar", "document_base64": "JVBERi0="})
    assert r.status_code == 422


def test_keycloak_or_storage_down_is_503_and_leaves_nothing(env):
    env.keycloak["down"] = True
    assert _submit(env.client).status_code == 503
    env.keycloak["down"] = False
    env.docs.fail_put = True
    assert _submit(env.client).status_code == 503
    assert env.pool.requests == {} and env.docs.objects == {}


def test_a_failed_insert_deletes_the_uploaded_pdf(env):
    env.pool.fail_insert = True
    assert _submit(env.client).status_code == 503
    assert env.docs.objects == {}


def test_the_review_is_due_in_ten_business_days():
    friday = datetime(2026, 12, 11, 9, tzinfo=timezone.utc)
    assert aa.add_business_days(friday, 10) == datetime(2026, 12, 25, 9, tzinfo=timezone.utc)
    saturday = datetime(2026, 12, 12, 9, tzinfo=timezone.utc)
    assert aa.add_business_days(saturday, 10) == datetime(2026, 12, 25, 9, tzinfo=timezone.utc)
    assert aa.add_business_days(friday, 1) == datetime(2026, 12, 14, 9, tzinfo=timezone.utc)


# ── The agent's view ────────────────────────────────────────────────────────

def test_an_agent_sees_only_their_own_requests(env):
    mine = _submit(env.client).json()["request_id"]
    theirs = _submit(env.client, agent="agent-2").json()["request_id"]
    headers = {**TOKEN, "X-User-ID": AGENT}
    listed = env.client.get("/authorized-agent/requests", headers=headers).json()["requests"]
    assert [r["request_id"] for r in listed] == [mine]
    assert env.client.get(f"/authorized-agent/requests/{mine}", headers=headers).status_code == 200
    assert env.client.get(f"/authorized-agent/requests/{theirs}", headers=headers).status_code == 404
    assert env.client.get("/authorized-agent/requests/not-a-uuid", headers=headers).status_code == 404


# ── Review ──────────────────────────────────────────────────────────────────

def test_the_admin_list_shows_waiting_requests_soonest_due_first_and_overdue(env):
    a = _submit(env.client).json()["request_id"]
    b = _submit(env.client, kind="export").json()["request_id"]
    env.pool.requests[b]["review_due_at"] = datetime.now(timezone.utc) - timedelta(hours=1)
    listed = _admin_list(env.client)
    assert [r["request_id"] for r in listed] == [b, a]
    assert listed[0]["overdue"] is True and listed[1]["overdue"] is False
    assert listed[0]["agent_id"] == AGENT and listed[0]["subject_user_id"] == SUBJECT_ID


def test_the_admin_can_read_the_signed_pdf(env):
    request_id = _submit(env.client).json()["request_id"]
    r = env.client.get(f"/admin/authorized-agents/{request_id}/document", headers=TOKEN)
    assert r.status_code == 200 and r.content == PDF and r.headers["content-type"] == "application/pdf"


def test_an_approved_erasure_still_waits_for_the_subjects_own_confirmation(env):
    request_id = _submit(env.client).json()["request_id"]
    r = _review(env.client, request_id)
    assert r.status_code == 200
    body = r.json()
    assert body["job_status"] == "pending_confirmation" and body["confirmation_expires_at"]
    assert body["request"]["status"] == "approved" and body["request"]["reviewed_by"] == ADMIN
    job = env.pool.jobs[body["job_id"]]
    assert job["user_id"] == SUBJECT_ID and job["agent_id"] == AGENT and job["requested_by"] == AGENT
    (msg,) = _to(env.mail, SUBJECT_EMAIL)
    assert "authorized agent" in msg.get_content()
    assert env.started == []
    assert env.client.post(f"/erasure/confirm/{_token(msg)}", headers=TOKEN).status_code == 200
    assert env.started == [body["job_id"]]


def test_a_power_of_attorney_runs_at_once_without_asking_the_subject(env):
    request_id = _submit(env.client, kind="export").json()["request_id"]
    body = _review(env.client, request_id, power_of_attorney=True, note="POA on file").json()
    assert body["job_status"] == "pending" and body["request"]["power_of_attorney"] is True
    assert _to(env.mail, SUBJECT_EMAIL) == []
    assert env.pool.jobs[body["job_id"]]["agent_id"] == AGENT
    agent_view = env.client.get(f"/authorized-agent/requests/{request_id}",
                                headers={**TOKEN, "X-User-ID": AGENT}).json()
    assert agent_view["job_id"] == body["job_id"] and "review_note" not in agent_view


def test_a_request_is_reviewed_once(env):
    request_id = _submit(env.client).json()["request_id"]
    assert _review(env.client, request_id).status_code == 200
    r = _review(env.client, request_id, admin=OTHER_ADMIN)
    assert r.status_code == 409 and r.json()["detail"]["error"] == "already_reviewed"
    assert _review(env.client, request_id, "reject").status_code == 409
    assert len(env.pool.jobs) == 1


def test_the_agent_cannot_review_their_own_request(env):
    request_id = _submit(env.client, agent=ADMIN).json()["request_id"]
    r = _review(env.client, request_id, admin=ADMIN)
    assert r.status_code == 409 and r.json()["detail"]["error"] == "own_request"
    assert _review(env.client, request_id, admin=OTHER_ADMIN).status_code == 200


def test_a_request_matching_no_account_can_only_be_rejected(env):
    request_id = _submit(env.client, email="nobody@example.com").json()["request_id"]
    r = _review(env.client, request_id)
    assert r.status_code == 409 and r.json()["detail"]["error"] == "no_matching_account"
    r = _review(env.client, request_id, "reject")
    assert r.status_code == 200 and r.json()["status"] == "rejected" and env.pool.jobs == {}


def test_an_approval_whose_email_fails_goes_back_to_waiting(env):
    request_id = _submit(env.client).json()["request_id"]
    env.mail.fail = True
    assert _review(env.client, request_id).status_code == 503
    assert env.pool.requests[request_id]["status"] == "pending_review"
    env.mail.fail = False
    assert _review(env.client, request_id).status_code == 200


@pytest.mark.parametrize("unset", ["smtp_host", "confirmation_secret"])
def test_without_email_set_up_an_approval_is_refused_not_run_unconfirmed(env, monkeypatch, unset):
    monkeypatch.setattr(settings, unset, "")
    erasure = _submit(env.client).json()["request_id"]
    export = _submit(env.client, kind="export").json()["request_id"]
    for request_id in (erasure, export):
        r = _review(env.client, request_id)
        assert r.status_code == 409 and r.json()["detail"]["error"] == "confirmation_unavailable"
        assert env.pool.requests[request_id]["status"] == "pending_review"
    assert env.pool.jobs == {} and env.started == []
    r = _review(env.client, export, power_of_attorney=True)                 # a power of attorney needs no email
    assert r.status_code == 200 and r.json()["job_status"] == "pending"


def test_a_subject_without_an_email_address_cannot_be_approved_unconfirmed(env):
    request_id = _submit(env.client).json()["request_id"]
    env.emails.pop(SUBJECT_ID)                                               # address removed since the request
    r = _review(env.client, request_id)
    assert r.status_code == 409 and r.json()["detail"]["error"] == "confirmation_unavailable"
    assert env.pool.requests[request_id]["status"] == "pending_review" and env.pool.jobs == {}


def test_without_email_set_up_a_users_own_request_still_runs(env, monkeypatch):
    monkeypatch.setattr(settings, "smtp_host", "")
    r = env.client.post("/erasure", headers={**TOKEN, "X-User-ID": SUBJECT_ID, "X-Public-Base-URL": BASE})
    assert r.status_code == 200 and r.json()["status"] == "pending" and len(env.started) == 1


def test_unknown_request_is_404(env):
    assert _review(env.client, "4b0c6f0e-0000-4000-8000-000000000000").status_code == 404
    assert env.client.get("/admin/authorized-agents/nope/document", headers=TOKEN).status_code == 404


# ── Telling the agent, reminding the DPO ────────────────────────────────────

AGENT_EMAIL = "agent@example.com"


def test_the_agent_is_told_of_an_approval_and_that_it_waits_for_the_subject(env):
    request_id = _submit(env.client).json()["request_id"]
    _review(env.client, request_id, note="SECRET-NOTE signature checked")
    (msg,) = _to(env.mail, AGENT_EMAIL)
    body = msg.get_content()
    assert "approved" in msg["Subject"] and request_id in body and "emailed a link to confirm" in body
    assert "SECRET-NOTE" not in body and SUBJECT_EMAIL not in body


def test_the_agent_is_told_of_a_rejection_but_never_why(env):
    request_id = _submit(env.client, email="nobody@example.com").json()["request_id"]
    _review(env.client, request_id, "reject", note="SECRET-NOTE no account with this email")
    (msg,) = _to(env.mail, AGENT_EMAIL)
    assert "not approved" in msg["Subject"] and "SECRET-NOTE" not in msg.get_content()
    assert "nobody@example.com" not in msg.get_content()


def test_a_notice_that_cannot_be_sent_leaves_the_review_standing(env):
    request_id = _submit(env.client).json()["request_id"]
    env.mail.fail = True
    r = _review(env.client, request_id, "reject")
    assert r.status_code == 200 and env.pool.requests[request_id]["status"] == "rejected"


def test_an_agent_without_an_email_address_is_not_told(env):
    request_id = _submit(env.client).json()["request_id"]
    env.emails.pop(AGENT)
    assert _review(env.client, request_id, "reject").status_code == 200
    assert _to(env.mail, AGENT_EMAIL) == []


@pytest.mark.asyncio
async def test_the_dpo_is_emailed_the_overdue_reviews_without_any_email_address(env, monkeypatch):
    monkeypatch.setattr(settings, "dpo_email", "dpo@example.com")
    late = _submit(env.client).json()["request_id"]
    _submit(env.client, kind="export")                                          # not due yet
    env.pool.requests[late]["review_due_at"] = datetime.now(timezone.utc) - timedelta(days=3, hours=1)
    service = env.client.app.state.authorized_agent_service
    assert await service.notify_overdue() == 1
    (msg,) = _to(env.mail, "dpo@example.com")
    body = msg.get_content()
    assert "1 authorized-agent request" in msg["Subject"] and late in body and "3 day(s) overdue" in body
    assert SUBJECT_EMAIL not in body and AGENT not in body


@pytest.mark.asyncio
async def test_without_a_dpo_address_overdue_reviews_are_only_logged(env, monkeypatch, caplog):
    monkeypatch.setattr(settings, "dpo_email", "")
    late = _submit(env.client).json()["request_id"]
    env.pool.requests[late]["review_due_at"] = datetime.now(timezone.utc) - timedelta(days=1)
    assert await env.client.app.state.authorized_agent_service.notify_overdue() == 1
    assert env.mail.sent == [] and "past their 10-business-day review deadline" in caplog.text


@pytest.mark.asyncio
async def test_nothing_overdue_sends_nothing(env, monkeypatch):
    monkeypatch.setattr(settings, "dpo_email", "dpo@example.com")
    _submit(env.client)
    assert await env.client.app.state.authorized_agent_service.notify_overdue() == 0
    assert env.mail.sent == []


@pytest.mark.asyncio
async def test_the_daily_reminder_goes_out_even_when_the_purge_fails(env, monkeypatch):
    monkeypatch.setattr(settings, "dpo_email", "dpo@example.com")
    late = _submit(env.client).json()["request_id"]
    env.pool.requests[late]["review_due_at"] = datetime.now(timezone.utc) - timedelta(days=1)
    service = env.client.app.state.authorized_agent_service

    async def broken():
        raise OSError("seaweedfs down")

    monkeypatch.setattr(service, "purge_expired", broken)
    await service.run_daily()
    assert len(_to(env.mail, "dpo@example.com")) == 1


# ── Retention ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_purge_deletes_old_requests_with_their_pdf_and_keeps_one_it_cannot(env):
    old = _submit(env.client).json()["request_id"]
    new = _submit(env.client).json()["request_id"]
    env.pool.requests[old]["submitted_at"] -= timedelta(days=settings.agent_record_retention_days + 1)
    service = env.client.app.state.authorized_agent_service
    env.docs.fail_delete = True
    assert await service.purge_expired() == 0 and old in env.pool.requests     # kept until its PDF goes
    env.docs.fail_delete = False
    assert await service.purge_expired() == 1
    assert list(env.pool.requests) == [new] and list(env.docs.objects) == [f"{new}.pdf"]


# ── Schema ──────────────────────────────────────────────────────────────────

def _statements(sql: str) -> list[str]:
    sql = re.sub(r"--[^\n]*|^\\[^\n]*", "", sql, flags=re.MULTILINE)
    return [s for s in (" ".join(part.split()) for part in sql.split(";")) if s]


def test_startup_ddl_matches_the_init_sql():
    init = (INIT_SQL / "012_gdpr_request_verification.sql").read_text(encoding="utf-8")
    assert _statements(init) == _statements(REQUEST_CONFIRMATION_DDL) + _statements(AUTHORIZED_AGENT_DDL)
