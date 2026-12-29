"""
GET /admin/keycloak/client/authenticate verifies a service token from GET /client/token.

Real RS256 tokens are signed with a throwaway key; requests.get serves the matching JWKS.

Run from the 06-authentication/ directory:
    python -m pytest tests/unit/test_client_authenticate.py -v
"""
import json
import logging
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import jwt
import pytest
from app.keycloak import client as kc_client
from app.main import app
from cryptography.hazmat.primitives.asymmetric import rsa

from tests.unit._direct_client import DirectClient

URL = "/admin/keycloak/client/authenticate"
ISS = "https://raptor.example:8443/realms/dhtsolution"


def _keypair(kid):
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update(kid=kid, use="sig", alg="RS256")
    return key, jwk


KEY, JWK = _keypair("k1")
OTHER_KEY, _ = _keypair("k1")  # same kid, different key -> bad signature


def _claims(**over):
    now = int(time.time())
    c = {"iss": ISS, "sub": "sa-uuid", "azp": "svc-a", "aud": ["raptor-guardrail"], "exp": now + 300, "iat": now,
         "preferred_username": "service-account-svc-a", "realm_access": {"roles": ["svc-role"]}}
    c.update(over)
    return c


def _tok(claims=None, key=KEY, kid="k1", alg="RS256"):
    return jwt.encode(claims or _claims(), key, algorithm=alg, headers={"kid": kid})


class _Resp:
    def __init__(self, body, status=200):
        self._body, self.status_code = body, status

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("http error")


@pytest.fixture(autouse=True)
def jwks(monkeypatch):
    kc_client._JWKS_CACHE.clear()
    state = {"keys": [JWK], "calls": 0, "fail": False}

    def fake_get(url, timeout):
        state["calls"] += 1
        assert url.endswith("/realms/dhtsolution/protocol/openid-connect/certs")
        return _Resp({}, 503) if state["fail"] else _Resp({"keys": state["keys"]})

    monkeypatch.setattr(kc_client.requests, "get", fake_get)
    yield state
    kc_client._JWKS_CACHE.clear()


@pytest.fixture
def http():
    return DirectClient()  # route functions called directly; see _direct_client.py


def _get(http, token, **params):
    return http.get(URL, params=params, headers={"Authorization": f"Bearer {token}"})


def test_valid_service_token(http):
    t = _tok()
    r = _get(http, t)
    assert r.status_code == 200
    body = r.json()
    assert body["authenticated"] is True
    assert body["client_id"] == "svc-a" and body["subject"] == "sa-uuid"
    assert body["audience"] == ["raptor-guardrail"] and body["roles"] == ["svc-role"]
    assert 0 < body["expires_in"] <= 300
    assert t not in r.text


def test_token_from_the_token_endpoint_is_accepted(http, monkeypatch):
    issued = _tok()

    def fake_post(url, data, timeout):
        return _Resp({"access_token": issued, "token_type": "Bearer", "expires_in": 300})

    monkeypatch.setattr(kc_client.requests, "post", fake_post)
    import base64

    basic = "Basic " + base64.b64encode(b"svc-a:a-long-enough-secret").decode()
    got = http.get("/admin/keycloak/client/token", headers={"Authorization": basic}).json()["access_token"]
    assert _get(http, got).status_code == 200


@pytest.mark.parametrize("make", [
    lambda: _tok(_claims(exp=int(time.time()) - 600)),
    lambda: _tok(key=OTHER_KEY),
    lambda: _tok(_claims(iss="https://x/realms/master")),
    lambda: _tok(_claims(iss="https://x/other")),
    lambda: jwt.encode(_claims(), "x" * 40, algorithm="HS256", headers={"kid": "k1"}),
    lambda: jwt.encode(_claims(), None, algorithm="none", headers={"kid": "k1"}),
    lambda: "not-a-jwt",
    lambda: _tok(kid="unknown"),
], ids=["expired", "bad-signature", "wrong-realm", "bad-issuer", "hs256", "alg-none", "garbage", "unknown-kid"])
def test_rejected_is_401(http, make):
    r = _get(http, make())
    assert r.status_code == 401
    assert r.headers["www-authenticate"] == "Bearer"


def test_audience_check(http):
    assert _get(http, _tok(), audience="raptor-guardrail").status_code == 200
    assert _get(http, _tok(), audience="someone-else").status_code == 401


def test_user_token_is_403(http):
    t = _tok(_claims(preferred_username="alice"))
    assert _get(http, t).status_code == 403


def test_missing_header_is_401(http):
    assert http.get(URL).status_code in (401, 403)  # HTTPBearer auto_error


def test_jwks_cached_and_refreshed_once_on_unknown_kid(http, jwks):
    _get(http, _tok())
    _get(http, _tok())
    assert jwks["calls"] == 1
    _get(http, _tok(kid="rotated"))
    assert jwks["calls"] == 2  # exactly one forced refresh


def test_rotated_key_is_picked_up(http, jwks):
    _get(http, _tok())
    new_key, new_jwk = _keypair("k2")
    jwks["keys"] = [JWK, new_jwk]
    assert _get(http, _tok(key=new_key, kid="k2")).status_code == 200


def test_jwks_outage_is_502(http, jwks):
    jwks["fail"] = True
    assert _get(http, _tok()).status_code == 502


def test_token_not_logged(http, caplog):
    t = _tok()
    with caplog.at_level(logging.DEBUG):
        _get(http, t)
        _get(http, "garbage-" + t[:20])
    assert t not in caplog.text


def test_openapi_lists_route_under_client_tag():
    op = app.openapi()["paths"][URL]["get"]
    assert op["tags"] == ["Client"]
