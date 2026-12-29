"""
sync_resources.py's realm roles: the sync creates every admin role the realm lacks, and
dht_developer must hold all of them. The realm-import JSON does the same on a brand-new realm;
this startup sync does it on an existing one, additively (never removes or changes a role).

Run from the 06-authentication/ directory:
    python -m pytest tests/unit/test_sync_realm_role_grants.py -v
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app import sync_resources as sr

GUARDRAIL = {"id": "f3b1e8a4", "name": "guardrail-admin", "composite": False, "clientRole": False}
A2A = {"id": "a976ea8f", "name": "a2a-admin", "composite": False, "clientRole": False}
TRAINING = {"id": "c7b370d8", "name": "training-admin", "composite": False, "clientRole": False}
MODEL = {"id": "316c3bdc", "name": "model-admin", "composite": False, "clientRole": False}
GDPR = {"id": "9d0a51e2", "name": "gdpr-admin", "composite": False, "clientRole": False}
MODERATION = {"id": "4be27f60", "name": "moderation-admin", "composite": False, "clientRole": False}
ALL_ADMIN = [GUARDRAIL, A2A, TRAINING, MODEL, GDPR, MODERATION]
ADMIN_NAMES = [r["name"] for r in ALL_ADMIN]
ROLES_BY_NAME = {r["name"]: r for r in ALL_ADMIN}
REALM_JSON = os.path.join(os.path.dirname(__file__), "..", "..", "realm-import", "dhtsolution-realm.json")


class _Resp:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self._body = body if body is not None else {}

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


@pytest.fixture
def kc(monkeypatch):
    state = {"users": [{"id": "u-1", "username": "dht_developer"}],
             "user_roles": [{"name": "Developer"}, {"name": "default-roles-dhtsolution"}],
             "roles": dict(ROLES_BY_NAME),
             "grants": [], "created": [], "create_status": 201, "get_params": []}
    roles_url = f"/admin/realms/{sr.KC_REALM}/roles"

    def _get(url, headers=None, params=None, timeout=None):
        state["get_params"].append(params)
        if url.endswith("/users"):
            return _Resp(200, state["users"])
        if url.endswith("/users/u-1/role-mappings/realm"):
            return _Resp(200, state["user_roles"])
        if f"{roles_url}/" in url:
            role = state["roles"].get(url.rsplit("/", 1)[1])
            return _Resp(200, role) if role else _Resp(404, {"error": "Could not find role"})
        raise AssertionError(f"unexpected GET {url}")

    def _post(url, headers=None, json=None, timeout=None):
        if url.endswith(roles_url):
            state["created"].append(json)
            return _Resp(state["create_status"])
        assert url.endswith(f"/admin/realms/{sr.KC_REALM}/users/u-1/role-mappings/realm")
        state["grants"].append(json)
        return _Resp(204)

    monkeypatch.setattr(sr.requests, "get", _get)
    monkeypatch.setattr(sr.requests, "post", _post)
    return state


# ── Role creation ─────────────────────────────────────────────────────────────

def test_every_admin_role_is_a_desired_role():
    assert set(sr.DESIRED_REALM_ROLES) == set(ADMIN_NAMES)


@pytest.mark.parametrize("role_name", ADMIN_NAMES)
def test_missing_role_is_created(kc, capsys, role_name):
    del kc["roles"][role_name]
    assert sr.sync_realm_roles("tok", apply=True) is True
    assert kc["created"] == [{"name": role_name, "description": sr.DESIRED_REALM_ROLES[role_name]}]
    out = capsys.readouterr().out
    assert f"DIFF  roles/{role_name}" in out
    assert "→ applied" in out


def test_existing_roles_are_left_alone(kc, capsys):
    assert sr.sync_realm_roles("tok", apply=True) is False
    assert kc["created"] == []
    out = capsys.readouterr().out
    for name in ADMIN_NAMES:
        assert f"OK    roles/{name}" in out


@pytest.mark.parametrize("role_name", ADMIN_NAMES)
def test_role_dry_run_reports_without_creating(kc, capsys, role_name):
    del kc["roles"][role_name]
    assert sr.sync_realm_roles("tok", apply=False) is True
    assert kc["created"] == []
    assert f"DIFF  roles/{role_name}" in capsys.readouterr().out


@pytest.mark.parametrize("role_name", ADMIN_NAMES)
def test_role_created_concurrently_is_not_an_error(kc, role_name):
    """409: another keycloak-api replica created it between our GET and POST."""
    del kc["roles"][role_name]
    kc["create_status"] = 409
    assert sr.sync_realm_roles("tok", apply=True) is True


@pytest.mark.parametrize("role_name", ADMIN_NAMES)
def test_role_creation_failure_raises(kc, role_name):
    del kc["roles"][role_name]
    kc["create_status"] = 403
    with pytest.raises(RuntimeError):
        sr.sync_realm_roles("tok", apply=True)


# ── Grants ────────────────────────────────────────────────────────────────────

def test_dht_developer_is_granted_every_admin_role():
    assert sr.DESIRED_REALM_ROLE_GRANTS["dht_developer"] == ADMIN_NAMES


def test_missing_grants_are_applied(kc, capsys):
    assert sr.sync_realm_role_grants("tok", apply=True) is True
    assert kc["grants"] == [ALL_ADMIN]
    assert {"username": "dht_developer", "exact": "true"} in kc["get_params"]
    assert "→ applied" in capsys.readouterr().out


def test_only_the_missing_grants_are_applied(kc):
    kc["user_roles"].append({"name": "guardrail-admin"})
    assert sr.sync_realm_role_grants("tok", apply=True) is True
    assert kc["grants"] == [[A2A, TRAINING, MODEL, GDPR, MODERATION]]


def test_already_granted_is_a_noop(kc):
    kc["user_roles"] += [{"name": n} for n in ADMIN_NAMES]
    assert sr.sync_realm_role_grants("tok", apply=True) is False
    assert kc["grants"] == []


def test_dry_run_reports_without_applying(kc, capsys):
    assert sr.sync_realm_role_grants("tok", apply=False) is True
    assert kc["grants"] == []
    assert f"DIFF  users/dht_developer realm roles: + {', '.join(ADMIN_NAMES)}" in capsys.readouterr().out


def test_missing_user_is_skipped(kc, capsys):
    kc["users"] = []
    assert sr.sync_realm_role_grants("tok", apply=True) is False
    assert kc["grants"] == []
    assert "SKIP  users/dht_developer" in capsys.readouterr().out


def test_non_exact_username_match_is_ignored(kc):
    """Keycloak's search can be fuzzy; only the exact username counts."""
    kc["users"] = [{"id": "u-2", "username": "dht_developer2"}]
    assert sr.sync_realm_role_grants("tok", apply=True) is False
    assert kc["grants"] == []


def test_one_missing_role_is_skipped_others_still_granted(kc, capsys):
    del kc["roles"]["a2a-admin"]
    assert sr.sync_realm_role_grants("tok", apply=True) is True
    assert kc["grants"] == [[GUARDRAIL, TRAINING, MODEL, GDPR, MODERATION]]
    assert "role not found" in capsys.readouterr().out


def test_all_roles_missing_from_keycloak_grants_nothing(kc, capsys):
    kc["roles"] = {}
    assert sr.sync_realm_role_grants("tok", apply=True) is False
    assert kc["grants"] == []
    assert "role not found" in capsys.readouterr().out


def test_roles_created_in_the_same_run_are_granted(kc, monkeypatch):
    """sync() runs sync_realm_roles before sync_realm_role_grants, so a role the first creates is
    granted by the second in the same start."""
    kc["roles"] = {}

    def _create(url, headers=None, json=None, timeout=None):
        if url.endswith("/roles"):
            kc["roles"][json["name"]] = {**ROLES_BY_NAME[json["name"]], "name": json["name"]}
            return _Resp(201)
        kc["grants"].append(json)
        return _Resp(204)

    monkeypatch.setattr(sr.requests, "post", _create)
    sr.sync_realm_roles("tok", apply=True)
    sr.sync_realm_role_grants("tok", apply=True)
    assert kc["grants"] == [ALL_ADMIN]


# ── Realm import (brand-new realm) ────────────────────────────────────────────

def test_realm_import_defines_and_grants_every_admin_role():
    with open(REALM_JSON, encoding="utf-8") as f:
        realm = json.load(f)
    names = [r["name"] for r in realm["roles"]["realm"]]
    for name in ADMIN_NAMES:
        assert names.count(name) == 1
    developer = next(u for u in realm["users"] if u["username"] == "dht_developer")
    assert set(ADMIN_NAMES) <= set(developer["realmRoles"])
    assert not developer.get("credentials"), "the developer account must ship without a password"


def test_a_new_admin_role_in_the_realm_import_cannot_be_left_out():
    with open(REALM_JSON, encoding="utf-8") as f:
        realm = json.load(f)
    admin_roles = {r["name"] for r in realm["roles"]["realm"] if r["name"].endswith("-admin")}
    assert admin_roles <= set(sr.DESIRED_REALM_ROLES)
    assert admin_roles <= set(sr.DESIRED_REALM_ROLE_GRANTS["dht_developer"])


def test_sync_creates_roles_before_granting(monkeypatch):
    calls = []
    monkeypatch.setattr(sr, "KC_PASS", "pw")
    monkeypatch.setattr(sr, "wait_for_keycloak", lambda *a: None)
    monkeypatch.setattr(sr, "get_admin_token", lambda: "tok")
    monkeypatch.setattr(sr, "sync_unmanaged_attribute_policy", lambda *a: False)
    monkeypatch.setattr(sr, "sync_realm_roles", lambda *a: calls.append("roles") or False)
    monkeypatch.setattr(sr, "sync_realm_role_grants", lambda *a: calls.append("grants") or False)
    monkeypatch.setattr(sr, "get_client_uuid", lambda *a: "c-1")
    monkeypatch.setattr(sr, "list_resources", lambda *a: [])
    sr.sync(apply=True, verbose=False, retries=1, retry_delay=0)
    assert calls == ["roles", "grants"]
