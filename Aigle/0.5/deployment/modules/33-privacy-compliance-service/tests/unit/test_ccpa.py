"""
PRIV-X6: unit tests for the CCPA endpoints -- correction, sensitive-data limit,
opt-out of sale and the privacy-rights status (services/ccpa_service.py,
routers/ccpa.py, ConsentStore.set_flag / withdraw_without_cascade, and the
consent grant refused while the limit is on).

Mocked -- no live Keycloak/Postgres/Redis. Keycloak can silently drop
unmanaged attributes, as the real one does.

Run from the 33-privacy-compliance-service/ directory:
    python -m pytest tests/unit/test_ccpa.py -v
"""
from __future__ import annotations

import copy
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from app.core.config import settings
from app.models.ccpa import LIMITED_PURPOSES
from app.models.consent import ConsentPurposeId
from app.models.rights import RectifiableField
from app.services import consent_store as consent_mod
from app.services.ccpa_service import CcpaService
from app.services.ccpa_state import CCPA_REQUEST_LOG_DDL
from app.services.consent_store import (
    ConsentStore,
    ConsentStoreError,
    SensitiveLimitActive,
)
from app.services.rights_service import RightsError, RightsService
from fastapi.testclient import TestClient
from keycloak.exceptions import KeycloakGetError

USER = "user-123"
LIMITED = [p.value for p in LIMITED_PURPOSES]


# ── Fakes ───────────────────────────────────────────────────────────────────

class _FakeKeycloakAdmin:
    def __init__(self, connection=None):
        self.users: dict = {}
        self.drop_unmanaged = False
        self.realm: dict = {"verifyEmail": True, "smtpServer": {"host": "smtp.example.com"}}

    async def a_get_realm(self, realm_name):
        return copy.deepcopy(self.realm)

    async def a_get_user(self, user_id):
        if user_id not in self.users:
            raise KeycloakGetError(error_message="User not found", response_code=404)
        return copy.deepcopy(self.users[user_id])

    async def a_update_user(self, user_id, payload):
        stored = copy.deepcopy(payload)
        if self.drop_unmanaged:
            stored["attributes"] = self.users[user_id].get("attributes", {})
        self.users[user_id] = stored


class _Conn:
    """The statements ccpa_service.py and ConsentStore issue, on in-memory tables."""

    def __init__(self, db):
        self.db = db

    def transaction(self):
        conn = self

        class _Tx:
            async def __aenter__(self):
                conn.snapshot = list(conn.db.history)

            async def __aexit__(self, exc_type, *exc):
                if exc_type is not None:  # roll back
                    conn.db.history = conn.snapshot
                return False

        return _Tx()

    async def executemany(self, sql, rows):
        assert "INSERT INTO gdpr_consent_history" in sql
        for user_id, purpose, action, ip_hash, _version, source in rows:
            self.db.history.append({"user_id": user_id, "purpose": purpose, "action": action,
                                    "ip_hash": ip_hash, "source": source})

    async def execute(self, sql, *args):
        self.db.cascades.append(sql)  # a partial-erasure job -- CCPA must never start one
        return "OK"

    async def fetchrow(self, sql, *args):
        sql = sql.strip()
        if sql.startswith("INSERT INTO ccpa_request_log"):
            user_id, request_type, detail = args
            now = datetime.now(timezone.utc)
            row = {"id": len(self.db.requests) + 1, "user_id": user_id, "request_type": request_type,
                   "status": "pending", "requested_at": now, "response_due_at": now + timedelta(days=45),
                   "completed_at": None, "detail": detail}
            self.db.requests.append(row)
            return dict(row)
        if sql.startswith("UPDATE ccpa_request_log"):
            request_id, status, done = args
            row = self.db.requests[request_id - 1]
            row.update(status=status, completed_at=datetime.now(timezone.utc) if status == "completed" else None,
                       detail=json.dumps({**json.loads(row["detail"]), **json.loads(done)}))
            return dict(row)
        raise AssertionError(sql)

    async def fetch(self, sql, *args):
        if "FROM ccpa_request_log" in sql:
            return [dict(r) for r in reversed(self.db.requests) if r["user_id"] == args[0]][:args[1]]
        if "FROM gdpr_erasure_jobs" in sql:
            return [j for j in self.db.jobs if j["user_id"] == args[0] and j["type"] in args[1]]
        if "FROM gdpr_consent_history" in sql:  # ConsentStore._last_grants
            return []
        raise AssertionError(sql)


class _Pool:
    def __init__(self):
        self.history: list = []
        self.cascades: list = []
        self.requests: list = []
        self.jobs: list = []

    def acquire(self):
        pool = self

        class _Ctx:
            async def __aenter__(self):
                return _Conn(pool)

            async def __aexit__(self, *exc):
                return False

        return _Ctx()


class _FakeRedis:
    def __init__(self):
        self.data: dict = {}

    async def set(self, key, value, ex=None):
        self.data[key] = value

    async def delete(self, key):
        self.data.pop(key, None)


class _Audit:
    def __init__(self):
        self.events: list = []

    async def emit(self, event, *, fail_closed=False):
        self.events.append(event)


@pytest.fixture
def svc(monkeypatch):
    monkeypatch.setattr(consent_mod, "KeycloakAdmin", _FakeKeycloakAdmin)
    monkeypatch.setattr(consent_mod, "KeycloakOpenIDConnection", lambda **kw: None)
    pool = _Pool()
    store = ConsentStore(pool=pool, redis=_FakeRedis(), orchestrator=None)
    store.admin.users[USER] = {
        "id": USER, "username": "alice", "email": "alice@example.com", "firstName": "Alice", "lastName": "Liu",
        "attributes": {"gdpr_consent_memory": ["true"], "gdpr_consent_analytics": ["false"],
                       "gdpr_consent_benchmark": ["true"], "gdpr_consent_voice_recording": ["true"],
                       "gdpr_consent_face_detection": ["true"], "gdpr_consent_voice_clone": ["false"]},
    }
    audit = _Audit()
    store.audit = audit
    rights = RightsService(pool=pool, consent_store=store)
    rights.audit = audit
    ccpa = CcpaService(pool=pool, consent_store=store, rights=rights)
    ccpa.audit = audit
    return ccpa


def _user(svc):
    return svc.consent_store.admin.users[USER]


def _attrs(svc):
    return _user(svc)["attributes"]


def _db(svc):
    return svc.pool


def _events(svc):
    return [(e.event_type, e.outcome) for e in svc.audit.events]


# ── Correction (§ 1798.106) ─────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_correct_updates_keycloak_and_records_the_45_day_deadline(svc):
    resp = await svc.correct(USER, RectifiableField.LAST_NAME, "Lin")
    assert _user(svc)["lastName"] == "Lin"
    assert resp.status == "completed" and resp.fields_corrected == ["lastName"]
    assert resp.response_due_by - resp.requested_at == timedelta(days=45)
    assert resp.completed_at is not None
    (row,) = _db(svc).requests
    assert (row["request_type"], row["status"]) == ("correction", "completed")
    assert json.loads(row["detail"]) == {"field": "lastName"}          # the field, never the value
    # One event, as a CCPA correction -- not also a gdpr.rectification.
    assert _events(svc) == [("ccpa.correction", "allow")]


@pytest.mark.asyncio
async def test_correct_with_an_invalid_email_is_rejected_and_logged(svc):
    with pytest.raises(RightsError) as err:
        await svc.correct(USER, RectifiableField.EMAIL, "not-an-email")
    assert err.value.status_code == 422
    assert _user(svc)["email"] == "alice@example.com"
    (row,) = _db(svc).requests
    assert (row["status"], row["completed_at"]) == ("rejected", None)
    # Refused before Keycloak, still counted: one ccpa.correction event, marked rejected.
    [event] = svc.audit.events
    assert (event.event_type, event.outcome) == ("ccpa.correction", "error")
    assert (event.metadata["rejected"], event.metadata["status_code"]) == (True, 422)


@pytest.mark.asyncio
async def test_correct_with_a_blank_value_never_blanks_the_field(svc):
    with pytest.raises(RightsError) as err:
        await svc.correct(USER, RectifiableField.LAST_NAME, "   ")
    assert err.value.status_code == 422
    assert _user(svc)["lastName"] == "Liu"
    assert _db(svc).requests[0]["status"] == "rejected"


@pytest.mark.asyncio
async def test_correct_is_failed_not_rejected_when_the_realm_cannot_be_read(svc, monkeypatch):
    async def unreadable(realm_name):
        raise KeycloakGetError(error_message="Forbidden", response_code=403)

    monkeypatch.setattr(svc.consent_store.admin, "a_get_realm", unreadable)
    with pytest.raises(RightsError) as err:
        await svc.correct(USER, RectifiableField.EMAIL, "alice.new@example.com")
    assert err.value.status_code == 503
    assert _db(svc).requests[0]["status"] == "failed"
    [event] = svc.audit.events
    assert (event.outcome, event.metadata["rejected"]) == ("error", False)


# ── Sensitive-data limit (§ 1798.121) ───────────────────────────────────────

@pytest.mark.asyncio
async def test_limit_withdraws_the_limited_purposes_without_deleting_data(svc):
    resp = await svc.limit_sensitive(USER, True, "iphash")
    assert resp.sensitive_limit and resp.changed and resp.data_deleted is False
    # voice_clone was already off, so it isn't reported as stopped.
    assert [p.value for p in resp.purposes_stopped] == ["voice_recording", "face_detection", "benchmark"]
    attrs = _attrs(svc)
    assert attrs["ccpa_sensitive_limit"] == ["true"]
    assert all(attrs[f"gdpr_consent_{p}"] == ["false"] for p in LIMITED)
    assert attrs["gdpr_consent_memory"] == ["true"]                     # not sensitive: untouched
    assert _db(svc).cascades == []                                      # no partial-erasure job
    assert svc.consent_store.redis.data == {f"gdpr:voice_recording_disabled:{USER}": "1"}
    assert {(h["purpose"], h["action"], h["source"]) for h in _db(svc).history} == {
        ("voice_recording", "withdraw", "ccpa_sensitive_limit"),
        ("face_detection", "withdraw", "ccpa_sensitive_limit"),
        ("benchmark", "withdraw", "ccpa_sensitive_limit"),
        ("ccpa_sensitive_limit", "withdraw", "ccpa_sensitive_limit"),
    }
    assert {c.category for c in resp.categories} >= {"biometric: voice", "biometric: face", "precise geolocation"}
    assert _events(svc) == [("ccpa.limit_sensitive", "allow")]
    assert _db(svc).requests[0]["status"] == "completed"


@pytest.mark.asyncio
async def test_limit_again_changes_nothing(svc):
    await svc.limit_sensitive(USER, True, None)
    history = len(_db(svc).history)
    resp = await svc.limit_sensitive(USER, True, None)
    assert (resp.changed, resp.purposes_stopped) == (False, [])
    assert len(_db(svc).history) == history


@pytest.mark.asyncio
@pytest.mark.parametrize("purpose", LIMITED_PURPOSES)
async def test_a_limited_purpose_cannot_be_granted_while_the_limit_is_on(svc, purpose):
    await svc.limit_sensitive(USER, True, None)
    with pytest.raises(SensitiveLimitActive):
        await svc.consent_store.set(USER, purpose, True, None)
    assert _attrs(svc)[f"gdpr_consent_{purpose.value}"] == ["false"]


@pytest.mark.asyncio
async def test_other_purposes_and_withdrawals_still_work_under_the_limit(svc):
    await svc.limit_sensitive(USER, True, None)
    assert (await svc.consent_store.set(USER, ConsentPurposeId.ANALYTICS, True, None)).changed
    await svc.consent_store.set(USER, ConsentPurposeId.FACE_DETECTION, False, None)   # withdrawing is never refused


@pytest.mark.asyncio
async def test_lifting_the_limit_leaves_the_purposes_off_until_granted_again(svc):
    await svc.limit_sensitive(USER, True, None)
    resp = await svc.limit_sensitive(USER, False, None)
    assert (resp.sensitive_limit, resp.changed, resp.purposes_stopped) == (False, True, [])
    assert "ccpa_sensitive_limit" not in _attrs(svc)
    assert _attrs(svc)["gdpr_consent_face_detection"] == ["false"]
    assert _db(svc).history[-1]["purpose"] == "ccpa_sensitive_limit"
    assert _db(svc).history[-1]["action"] == "grant"
    assert (await svc.consent_store.set(USER, ConsentPurposeId.FACE_DETECTION, True, None)).changed


@pytest.mark.asyncio
async def test_limit_not_kept_by_keycloak_fails_and_is_logged(svc):
    svc.consent_store.admin.drop_unmanaged = True
    with pytest.raises(ConsentStoreError):
        await svc.limit_sensitive(USER, True, None)
    assert _db(svc).requests[0]["status"] == "failed"
    assert _events(svc) == [("ccpa.limit_sensitive", "error")]


@pytest.mark.asyncio
async def test_limit_whose_flag_write_fails_after_the_withdrawals_is_partial(svc, monkeypatch):
    async def flag_fails(*args, **kwargs):
        raise ConsentStoreError("Keycloak did not persist ccpa_sensitive_limit")

    monkeypatch.setattr(svc.consent_store, "set_flag", flag_fails)
    with pytest.raises(ConsentStoreError):                          # the caller still sees the real error
        await svc.limit_sensitive(USER, True, None)
    assert all(_attrs(svc)[f"gdpr_consent_{p}"] == ["false"] for p in LIMITED)   # those did commit
    (row,) = _db(svc).requests
    assert (row["status"], row["completed_at"]) == ("partial", None)
    stopped = ["voice_recording", "face_detection", "benchmark"]
    assert json.loads(row["detail"]) == {"limit": True, "purposes_stopped": stopped, "flag_written": False}
    [event] = svc.audit.events
    assert (event.outcome, event.metadata["purposes_stopped"]) == ("error", stopped)
    assert (await svc.privacy_rights(USER)).requests[0].status == "partial"


@pytest.mark.asyncio
async def test_limit_whose_flag_write_fails_with_nothing_withdrawn_is_plain_failed(svc, monkeypatch):
    for p in LIMITED:
        _attrs(svc)[f"gdpr_consent_{p}"] = ["false"]

    async def flag_fails(*args, **kwargs):
        raise ConsentStoreError("down")

    monkeypatch.setattr(svc.consent_store, "set_flag", flag_fails)
    with pytest.raises(ConsentStoreError):
        await svc.limit_sensitive(USER, True, None)
    assert _db(svc).requests[0]["status"] == "failed"


# ── Opt-out of sale / sharing (§ 1798.120) ──────────────────────────────────

@pytest.mark.asyncio
async def test_opt_out_records_the_choice_and_confirms_nothing_is_sold(svc):
    resp = await svc.opt_out_of_sale(USER, "iphash")
    assert resp.model_dump() == {"opted_out": True, "changed": True, "sells_data": False,
                                 "shares_data_for_cross_context_behavioral_advertising": False}
    assert _attrs(svc)["ccpa_opt_out_of_sale"] == ["true"]
    assert _db(svc).history == [{"user_id": USER, "purpose": "ccpa_sale_sharing", "action": "withdraw",
                                 "ip_hash": "iphash", "source": "ccpa_opt_out_of_sale"}]
    assert _events(svc) == [("ccpa.opt_out", "allow")]
    assert (await svc.opt_out_of_sale(USER, None)).changed is False
    assert len(_db(svc).history) == 1


@pytest.mark.asyncio
async def test_opt_out_not_kept_by_keycloak_rolls_back_the_history_row(svc):
    svc.consent_store.admin.drop_unmanaged = True
    with pytest.raises(ConsentStoreError):
        await svc.opt_out_of_sale(USER, None)
    assert _db(svc).history == []
    assert _db(svc).requests[0]["status"] == "failed"


# ── Privacy-rights status ───────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_privacy_rights_reports_every_choice_and_request(svc):
    _db(svc).jobs = [
        {"job_id": "j-1", "user_id": USER, "type": "export", "status": "completed",
         "requested_at": datetime(2026, 12, 1, tzinfo=timezone.utc), "completed_at": None},
        {"job_id": "j-2", "user_id": USER, "type": "consent_withdrawal", "status": "completed",
         "requested_at": datetime(2026, 12, 2, tzinfo=timezone.utc), "completed_at": None},
    ]
    await svc.correct(USER, RectifiableField.FIRST_NAME, "Alicia")
    await svc.limit_sensitive(USER, True, None)
    await svc.opt_out_of_sale(USER, None)
    rights = await svc.privacy_rights(USER)
    assert rights.opted_out_of_sale and rights.sensitive_limit and rights.sells_data is False
    assert rights.limited_purposes == dict.fromkeys(LIMITED, False)
    assert [r.request_type for r in rights.requests] == ["opt_out_of_sale", "limit_sensitive", "correction"]
    assert [j.job_id for j in rights.dsar_requests] == ["j-1"]          # consent-withdrawal jobs aren't DSARs


@pytest.mark.asyncio
async def test_privacy_rights_for_a_user_who_made_no_choice(svc):
    rights = await svc.privacy_rights(USER)
    assert (rights.opted_out_of_sale, rights.sensitive_limit, rights.requests, rights.dsar_requests) == (
        False, False, [], [])


@pytest.mark.asyncio
async def test_privacy_rights_reads_an_unset_purpose_as_its_default(svc):
    # A user from before GD-5: GET /consent reports the defaults, so must this.
    for p in LIMITED:
        del _attrs(svc)[f"gdpr_consent_{p}"]
    rights = await svc.privacy_rights(USER)
    assert rights.limited_purposes == {"voice_recording": False, "face_detection": False,
                                       "voice_clone": False, "benchmark": True}
    assert "gdpr_consent_benchmark" not in _attrs(svc)                  # a read writes nothing
    consent = await svc.consent_store.get(USER)
    assert {r.id.value: r.granted for r in consent.purposes if r.id.value in LIMITED} == rights.limited_purposes


# ── DDL ─────────────────────────────────────────────────────────────────────

def _table(sql: str) -> str:
    start = sql.index("CREATE TABLE IF NOT EXISTS ccpa_request_log")
    end = sql.index("(user_id, requested_at DESC);", start)
    return re.sub(r"\s+", " ", sql[start:end])


@pytest.mark.parametrize("name", ["011_ccpa_rights.sql", "002_gdpr.sql"])
def test_startup_ddl_matches_the_database_init_sql(name):
    init = Path(__file__).resolve().parents[3] / "03-database" / "init" / "postgresql" / name
    assert _table(CCPA_REQUEST_LOG_DDL) == _table(init.read_text(encoding="utf-8"))


# ── Routes ──────────────────────────────────────────────────────────────────

@pytest.fixture
def api(svc):
    from app.main import app
    app.state.ccpa_service = svc
    app.state.consent_store = svc.consent_store
    return TestClient(app, headers={"X-Internal-Token": settings.internal_token})


def test_routes_require_internal_token(svc):
    from app.main import app
    app.state.ccpa_service = svc
    bare = TestClient(app)
    for path in ("/ccpa/correct", "/ccpa/limit-sensitive", "/ccpa/opt-out-of-sale"):
        assert bare.post(path, json={}, headers={"X-User-ID": USER}).status_code == 401
    assert bare.get("/ccpa/privacy-rights", headers={"X-User-ID": USER}).status_code == 401


def test_routes_need_the_user(api):
    assert api.post("/ccpa/opt-out-of-sale").status_code == 400
    assert api.get("/ccpa/privacy-rights").status_code == 400


def test_correct_route(api, svc):
    r = api.post("/ccpa/correct", headers={"X-User-ID": USER}, json={"field": "lastName", "value": "Lin"})
    assert r.status_code == 200 and r.json()["fields_corrected"] == ["lastName"]
    r = api.post("/ccpa/correct", headers={"X-User-ID": USER}, json={"field": "email", "value": "nope"})
    assert r.status_code == 422
    r = api.post("/ccpa/correct", headers={"X-User-ID": USER}, json={"field": "lastName", "value": ""})
    assert r.status_code == 422
    r = api.post("/ccpa/correct", headers={"X-User-ID": USER}, json={"field": "lastName", "value": "x" * 256})
    assert r.status_code == 422


def test_limit_route_defaults_to_on_and_blocks_a_consent_grant(api, svc):
    r = api.post("/ccpa/limit-sensitive", headers={"X-User-ID": USER, "X-Forwarded-For": "203.0.113.7"})
    assert r.status_code == 200 and r.json()["sensitive_limit"] is True
    assert _db(svc).history[0]["ip_hash"] not in (None, "203.0.113.7")
    r = api.put("/consent/face_detection", headers={"X-User-ID": USER}, json={"granted": True})
    assert r.status_code == 409 and "CCPA" in r.json()["detail"]
    r = api.post("/ccpa/limit-sensitive", headers={"X-User-ID": USER}, json={"limit": False})
    assert r.status_code == 200 and r.json()["sensitive_limit"] is False


def test_sensitive_limit_status_route(api):
    def status():
        return api.get("/ccpa/sensitive-limit/status", headers={"X-User-ID": USER})

    assert status().json() == {"sensitive_limit": False}
    api.post("/ccpa/limit-sensitive", headers={"X-User-ID": USER})
    assert status().json() == {"sensitive_limit": True}
    assert api.get("/ccpa/sensitive-limit/status", headers={"X-User-ID": "nobody"}).status_code == 404


def test_opt_out_and_privacy_rights_routes(api):
    assert api.post("/ccpa/opt-out-of-sale", headers={"X-User-ID": USER}).json()["sells_data"] is False
    body = api.get("/ccpa/privacy-rights", headers={"X-User-ID": USER}).json()
    assert body["opted_out_of_sale"] is True and body["requests"][0]["request_type"] == "opt_out_of_sale"
    assert api.get("/ccpa/privacy-rights", headers={"X-User-ID": "nobody"}).status_code == 404
