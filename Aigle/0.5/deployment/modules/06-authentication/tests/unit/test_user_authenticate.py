"""
GET /admin/keycloak/user/authenticate verifies an end-user token forwarded by a gateway
(CF-3 / GRD-X2 dual identity: service token in Authorization, user token in X-User-Authorization).

Reuses test_client_authenticate.py's throwaway RS256 key and fake JWKS.

Run from the 06-authentication/ directory:
    python -m pytest tests/unit/test_user_authenticate.py -v
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import jwt
import pytest
from app.main import app

from tests.unit._direct_client import DirectClient
from tests.unit.test_client_authenticate import OTHER_KEY, _claims, _tok, jwks  # noqa: F401 (fixture)

URL = "/admin/keycloak/user/authenticate"


def _user(**over):
    base = {"sub": "user-uuid", "azp": "raptor", "preferred_username": "alice",
            "realm_access": {"roles": ["user_basic", "guardrail-admin"]}}
    base.update(over)
    return _claims(**base)


@pytest.fixture
def http():
    return DirectClient()


def _get(http, token, **params):
    return http.get(URL, params=params, headers={"Authorization": f"Bearer {token}"})


def test_valid_user_token_returns_subject_and_roles(http):
    t = _tok(_user())
    r = _get(http, t)
    assert r.status_code == 200
    body = r.json()
    assert body["authenticated"] is True
    assert body["subject"] == "user-uuid" and body["username"] == "alice"
    assert body["roles"] == ["user_basic", "guardrail-admin"]
    assert 0 < body["expires_in"] <= 300
    assert t not in r.text


def test_service_account_token_is_403(http):
    assert _get(http, _tok(_claims())).status_code == 403


def test_token_without_sub_is_403(http):
    claims = _user()
    claims.pop("sub")
    assert _get(http, _tok(claims)).status_code == 403


@pytest.mark.parametrize("make", [
    lambda: _tok(_user(exp=int(time.time()) - 600)),
    lambda: _tok(_user(), key=OTHER_KEY),
    lambda: _tok(_user(iss="https://x/realms/master")),
    lambda: jwt.encode(_user(), "x" * 40, algorithm="HS256", headers={"kid": "k1"}),
    lambda: "not-a-jwt",
], ids=["expired", "bad-signature", "wrong-realm", "hs256", "garbage"])
def test_rejected_is_401(http, make):
    r = _get(http, make())
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_jwks_outage_is_502(http, jwks):  # noqa: F811
    jwks["fail"] = True
    assert _get(http, _tok(_user())).status_code == 502


def test_openapi_lists_route():
    assert app.openapi()["paths"][URL]["get"]["tags"] == ["Client"]
