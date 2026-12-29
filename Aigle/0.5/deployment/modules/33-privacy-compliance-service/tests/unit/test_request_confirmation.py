"""PRIV-X2: email confirmation of a self-submitted erasure or export.

RequestConfirmation runs for real against an in-memory gdpr_erasure_jobs;
the orchestrators are fakes that share it, so the routes are tested end to
end without PostgreSQL, Keycloak or an SMTP server."""
from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

import pytest
from app.core.config import settings
from app.models.job import ErasureJob, ExportJob, JobStatus
from app.routers import erasure as erasure_router
from app.routers import export as export_router
from app.services import request_confirmation as rc
from app.services.request_confirmation import RequestConfirmation
from fastapi import FastAPI
from fastapi.testclient import TestClient

USER, ADMIN = "user-1", "admin-1"
BASE = "https://raptor.example.com:8013"
TOKEN = {"X-Internal-Token": settings.internal_token}


# ── Fakes ───────────────────────────────────────────────────────────────────

class _Conn:
    def __init__(self, jobs: dict[str, dict]):
        self.jobs = jobs

    async def execute(self, sql, *a):
        if "confirmation_token = $3, confirmation_expires_at = $4" in sql:       # send_link
            self.jobs[a[0]].update(status=a[1], confirmation_token=a[2], confirmation_expires_at=a[3])
        elif "superseded" in sql:                                                 # supersede
            for j in self.jobs.values():
                if j["user_id"] == a[0] and j["type"] == a[1] and j["status"] == a[3] and j["job_id"] != a[4]:
                    j.update(status=a[2], confirmation_token=None, notes="superseded by a later request")
        elif sql.startswith("UPDATE gdpr_erasure_jobs SET status = $2, confirmation_token = NULL, notes = $3"):
            self.jobs[a[0]].update(status=a[1], confirmation_token=None, notes=a[2])  # _close
        else:
            raise AssertionError(sql)

    async def fetchrow(self, sql, *a):
        if sql.startswith("SELECT status, confirmation_expires_at"):             # confirm: why it failed
            job = self.jobs.get(a[0])
            return job if job and job["type"] == a[1] else None
        assert "confirmed_at = $4" in sql, sql                                   # confirm
        job = self.jobs.get(a[0])
        if (job and job["type"] == a[1] and job["status"] == a[4] and job["confirmation_token"] == a[5]
                and job["confirmation_expires_at"] > a[3]):
            job.update(status=a[2], confirmation_token=None, confirmed_at=a[3])
            return {"user_id": job["user_id"]}
        return None

    async def fetch(self, sql, *a):
        assert "not confirmed in time" in sql, sql                               # expire_stale
        out = []
        for j in self.jobs.values():
            if j["status"] == a[1] and j["confirmation_expires_at"] and j["confirmation_expires_at"] <= a[2]:
                j.update(status=a[0], confirmation_token=None, notes="not confirmed in time")
                out.append({"job_id": j["job_id"]})
        return out


class _Pool:
    def __init__(self):
        self.jobs: dict[str, dict] = {}

    def acquire(self):
        pool = self

        class _Ctx:
            async def __aenter__(self):
                return _Conn(pool.jobs)

            async def __aexit__(self, *exc):
                return False

        return _Ctx()


class _Orchestrator:
    """The parts of ErasureOrchestrator / ExportOrchestrator the routes use."""

    def __init__(self, pool: _Pool, job_type: str):
        self.pool, self.job_type = pool, job_type

    async def retained_records(self):
        return []

    async def find_active_or_completed_job(self, user_id):
        mine = [j for j in self.pool.jobs.values() if j["user_id"] == user_id and j["type"] == "erasure"]
        if not mine:
            return None
        j = mine[-1]
        return ErasureJob(job_id=j["job_id"], user_id=user_id, requested_at=j["requested_at"],
                          requested_by=j["requested_by"], status=JobStatus(j["status"]), agent_id=j["agent_id"])

    async def create_job(self, user_id, requested_by, status=JobStatus.PENDING, agent_id=None):
        job_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc)
        self.pool.jobs[job_id] = {"job_id": job_id, "type": self.job_type, "user_id": user_id, "requested_at": now,
                                  "requested_by": requested_by, "status": status.value, "confirmation_token": None,
                                  "confirmation_expires_at": None, "confirmed_at": None, "notes": None,
                                  "agent_id": agent_id}
        cls = ErasureJob if self.job_type == "erasure" else ExportJob
        return cls(job_id=job_id, user_id=user_id, requested_at=now, requested_by=requested_by, status=status,
                   agent_id=agent_id)

    async def run(self, job_id):
        self.pool.jobs[job_id]["ran"] = True


class _Mailbox:
    def __init__(self):
        self.sent: list[EmailMessage] = []
        self.fail = False

    async def __call__(self, msg):
        if self.fail:
            raise OSError("connection refused")
        self.sent.append(msg)

    def link(self) -> str:
        body = self.sent[-1].get_content()
        return next(line for line in body.splitlines() if "/confirm/" in line).strip()

    def token(self) -> str:
        return self.link().rsplit("/", 1)[1]


@pytest.fixture
def configured(monkeypatch):
    monkeypatch.setattr(settings, "smtp_host", "smtp.example.com")
    monkeypatch.setattr(settings, "confirmation_secret", "s3cret-for-tests")


@pytest.fixture
def env(monkeypatch, configured):
    pool, mail = _Pool(), _Mailbox()
    emails = {USER: "alice@example.com"}

    async def email_of(user_id):
        return emails.get(user_id)

    app = FastAPI()
    app.include_router(erasure_router.router)
    app.include_router(export_router.router)
    app.state.orchestrator = _Orchestrator(pool, "erasure")
    app.state.export_orchestrator = _Orchestrator(pool, "export")
    app.state.request_confirmation = RequestConfirmation(pool=pool, user_email=email_of, send=mail)
    app.state.background_tasks = set()
    started: list[str] = []
    monkeypatch.setattr(erasure_router, "start_erasure", lambda _app, job_id: started.append(job_id))

    async def no_hold(_pool, _user):
        return None

    monkeypatch.setattr(erasure_router, "active_hold", no_hold)
    return TestClient(app), pool, mail, started, emails


def _submit(client, kind="erasure", user=USER, by=None, base=BASE):
    headers = {**TOKEN, "X-User-ID": user}
    if by:
        headers["X-Requested-By"] = by
    if base:
        headers["X-Public-Base-URL"] = base
    return client.post(f"/{kind}", headers=headers)


# ── Tokens ──────────────────────────────────────────────────────────────────

def test_a_token_reads_back_and_any_change_breaks_it(configured):
    expires = datetime(2026, 12, 20, tzinfo=timezone.utc)
    token = rc.make_token("erasure", "job-1", expires)
    assert rc.read_token(token) == ("erasure", "job-1", expires)
    kind, job, exp, nonce, sig = token.split(".")
    assert rc.read_token(f"export.{job}.{exp}.{nonce}.{sig}") is None              # type swapped
    assert rc.read_token(f"{kind}.job-2.{exp}.{nonce}.{sig}") is None              # another job
    assert rc.read_token(f"{kind}.{job}.{int(exp) + 86400}.{nonce}.{sig}") is None  # expiry extended
    assert rc.read_token(token + "x") is None and rc.read_token("garbage") is None


def test_a_token_signed_with_another_secret_is_refused(monkeypatch, configured):
    token = rc.make_token("erasure", "job-1", datetime(2026, 12, 20, tzinfo=timezone.utc))
    monkeypatch.setattr(settings, "confirmation_secret", "another")
    assert rc.read_token(token) is None


# ── Erasure ─────────────────────────────────────────────────────────────────

def test_a_self_erasure_waits_for_the_emailed_link(env):
    client, pool, mail, started, _ = env
    r = _submit(client)
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "pending_confirmation" and body["confirmation_expires_at"]
    assert started == []                                                       # nothing runs yet
    (msg,) = mail.sent
    assert msg["To"] == "alice@example.com" and "cannot be undone" in msg.get_content()
    assert mail.link().startswith(f"{BASE}/api/{settings.api_version}/gdpr/erasure/confirm/")
    job = pool.jobs[body["job_id"]]
    assert job["confirmation_token"] == rc.token_hash(mail.token())             # only the hash is stored
    assert mail.token() not in str(job)


def test_the_link_starts_the_erasure_once(env):
    client, pool, mail, started, _ = env
    job_id = _submit(client).json()["job_id"]
    r = client.post(f"/erasure/confirm/{mail.token()}", headers=TOKEN)
    assert r.status_code == 200 and r.json()["status"] == "pending" and started == [job_id]
    assert pool.jobs[job_id]["confirmed_at"] is not None and pool.jobs[job_id]["confirmation_token"] is None
    again = client.post(f"/erasure/confirm/{mail.token()}", headers=TOKEN)
    assert again.status_code == 409 and started == [job_id]                    # single use


def test_using_one_link_voids_any_other_still_waiting(env):
    client, pool, mail, started, _ = env
    a = _submit(client).json()["job_id"]
    link_a = mail.token()
    b = str(uuid.uuid4())                                   # a second job from a racing submit
    pool.jobs[b] = {**pool.jobs[a], "job_id": b}
    assert client.post(f"/erasure/confirm/{link_a}", headers=TOKEN).status_code == 200
    assert pool.jobs[b]["status"] == "expired" and started == [a]


def test_an_export_link_cannot_confirm_an_erasure(env):
    client, _, mail, started, _ = env
    _submit(client)
    assert client.post(f"/export/confirm/{mail.token()}", headers=TOKEN).status_code == 404
    assert client.post("/erasure/confirm/not.a.real.token.at-all", headers=TOKEN).status_code == 404
    assert started == []


def test_asking_again_sends_a_fresh_link_and_the_old_one_stops_working(env):
    client, pool, mail, _, _ = env
    first = _submit(client).json()["job_id"]
    old = mail.token()
    second = _submit(client).json()["job_id"]
    assert first == second and len(mail.sent) == 2 and len(pool.jobs) == 1
    assert client.post(f"/erasure/confirm/{old}", headers=TOKEN).status_code == 409
    assert client.post(f"/erasure/confirm/{mail.token()}", headers=TOKEN).status_code == 200


def test_an_expired_link_is_refused_and_the_job_expires(env, monkeypatch):
    client, pool, mail, started, _ = env
    monkeypatch.setattr(settings, "confirmation_ttl_hours", -1)                 # already past its expiry
    job_id = _submit(client).json()["job_id"]
    r = client.post(f"/erasure/confirm/{mail.token()}", headers=TOKEN)
    assert r.status_code == 410 and started == []
    assert pool.jobs[job_id]["status"] == "expired"
    assert _submit(client).json()["job_id"] != job_id                          # a new request starts over


def test_a_link_the_sweep_already_expired_is_410_not_409(env):
    client, pool, mail, started, _ = env
    job_id = _submit(client).json()["job_id"]
    pool.jobs[job_id]["confirmation_expires_at"] = datetime.now(timezone.utc) - timedelta(minutes=1)
    assert client.post(f"/erasure/confirm/{mail.token()}", headers=TOKEN).status_code == 410
    assert pool.jobs[job_id]["status"] == "expired" and started == []


@pytest.mark.asyncio
async def test_the_hourly_sweep_expires_unused_links(env):
    _client, pool, _, _, _ = env
    confirmation = RequestConfirmation(pool=pool, user_email=None)
    pool.jobs["j"] = {"job_id": "j", "type": "export", "user_id": USER, "status": "pending_confirmation",
                      "confirmation_token": "h", "confirmed_at": None, "notes": None,
                      "confirmation_expires_at": datetime.now(timezone.utc) - timedelta(minutes=1)}
    assert await confirmation.expire_stale() == 1
    assert pool.jobs["j"]["status"] == "expired" and pool.jobs["j"]["confirmation_token"] is None


def test_an_admins_erasure_runs_at_once_and_replaces_a_waiting_one(env):
    client, pool, mail, started, _ = env
    waiting = _submit(client).json()["job_id"]
    r = _submit(client, by=ADMIN)
    assert r.json()["status"] == "pending" and started == [r.json()["job_id"]] and len(mail.sent) == 1
    assert pool.jobs[waiting]["status"] == "expired"
    assert client.post(f"/erasure/confirm/{mail.token()}", headers=TOKEN).status_code == 409


def test_an_email_that_cannot_be_sent_answers_503_and_leaves_nothing_waiting(env):
    client, pool, mail, started, _ = env
    mail.fail = True
    r = _submit(client)
    assert r.status_code == 503 and started == []
    (job,) = pool.jobs.values()
    assert job["status"] == "expired" and job["confirmation_token"] is None


@pytest.mark.parametrize("unset", ["smtp_host", "confirmation_secret"])
def test_without_smtp_or_secret_the_erasure_runs_at_once(env, monkeypatch, unset):
    client, _, mail, started, _ = env
    monkeypatch.setattr(settings, unset, "")
    r = _submit(client)
    assert r.json()["status"] == "pending" and len(started) == 1 and mail.sent == []


def test_a_user_without_an_email_address_is_not_left_unable_to_erase(env):
    client, _, mail, started, emails = env
    emails.clear()
    assert _submit(client).json()["status"] == "pending" and len(started) == 1 and mail.sent == []


def test_an_email_lookup_failure_answers_503_rather_than_skipping(env):
    client, _, mail, started, _ = env

    async def keycloak_down(_user_id):
        raise RuntimeError("keycloak down")

    client.app.state.request_confirmation.user_email = keycloak_down
    assert _submit(client).status_code == 503 and started == [] and mail.sent == []


# ── Export ──────────────────────────────────────────────────────────────────

def test_a_self_export_waits_for_its_link_then_runs(env):
    client, pool, mail, _, _ = env
    body = _submit(client, "export").json()
    assert body["status"] == "pending_confirmation" and body["confirmation_expires_at"]
    assert "download" in mail.sent[-1].get_content() and "/gdpr/export/confirm/" in mail.link()
    r = client.post(f"/export/confirm/{mail.token()}", headers=TOKEN)
    assert r.status_code == 200 and r.json()["job_type"] == "export"
    assert pool.jobs[body["job_id"]].get("ran") is True


def test_a_second_export_request_replaces_the_waiting_one(env):
    client, pool, mail, _, _ = env
    first = _submit(client, "export").json()["job_id"]
    old = mail.token()
    second = _submit(client, "export").json()["job_id"]
    assert first != second and pool.jobs[first]["status"] == "expired"
    assert client.post(f"/export/confirm/{old}", headers=TOKEN).status_code == 409


def test_an_admins_export_runs_at_once(env):
    client, _, mail, _, _ = env
    body = _submit(client, "export", by=ADMIN).json()
    assert body["status"] == "pending" and mail.sent == []


# ── Settings ────────────────────────────────────────────────────────────────

def test_the_confirmation_secret_is_long_or_unset():
    from app.core.config import Settings
    from pydantic import ValidationError
    assert Settings(internal_token="t", confirmation_secret="<your_confirmation_secret>").confirmation_secret == ""
    assert Settings(internal_token="t", confirmation_secret="a" * 32).confirmation_secret == "a" * 32
    with pytest.raises(ValidationError):
        Settings(internal_token="t", confirmation_secret="short")
    with pytest.raises(ValidationError):
        Settings(internal_token="t", confirmation_ttl_hours=0)
