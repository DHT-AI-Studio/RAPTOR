"""
GET /admin/keycloak/client/token returns a client_credentials token (HTTP Basic credentials).

Keycloak is faked: requests.post records what would be sent.

Run from the 06-authentication/ directory:
    python -m pytest tests/unit/test_client_token.py -v
"""
import base64
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.keycloak import client as kc_client
from app.main import app

from tests.unit._direct_client import DirectClient

SECRET = "s3cr3t-value-0123456789"
TOKEN = "eyJ.fake.access-token"
URL = "/admin/keycloak/client/token"


class _Resp:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self._body = body if body is not None else {}
        self.text = ""

    def json(self):
        return self._body


def _basic(user="svc-new", pw=SECRET):
    return {"Authorization": "Basic " + base64.b64encode(f"{user}:{pw}".encode()).decode()}


@pytest.fixture
def kc(monkeypatch):
    sent = []
    state = {"resp": _Resp(200, {"access_token": TOKEN, "token_type": "Bearer", "expires_in": 300,
                                 "refresh_expires_in": 0, "scope": "profile"})}

    def fake_post(url, data, timeout):
        sent.append({"url": url, "data": data})
        return state["resp"]

    monkeypatch.setattr(kc_client.requests, "post", fake_post)
    return sent, state


@pytest.fixture
def http():
    return DirectClient()  # route functions called directly; see _direct_client.py


def test_sends_client_credentials_form_to_realm_token_url(kc, http):
    sent, _ = kc
    http.get(URL, headers=_basic())
    assert sent[0]["url"].endswith("/realms/dhtsolution/protocol/openid-connect/token")
    assert sent[0]["data"] == {"grant_type": "client_credentials", "client_id": "svc-new", "client_secret": SECRET}


def test_200_returns_only_token_fields_with_no_store(kc, http):
    r = http.get(URL, headers=_basic())
    assert r.status_code == 200
    assert r.json() == {"access_token": TOKEN, "token_type": "Bearer", "expires_in": 300}
    assert r.headers["cache-control"] == "no-store"
    assert SECRET not in r.text


def test_keycloak_401_is_401_with_error_text(kc, http):
    _, state = kc
    state["resp"] = _Resp(401, {"error": "unauthorized_client", "error_description": "Invalid client secret"})
    r = http.get(URL, headers=_basic())
    assert r.status_code == 401
    assert "Invalid client secret" in r.json()["detail"]
    assert r.headers["www-authenticate"] == "Basic"
    assert SECRET not in r.text


def test_other_keycloak_errors_pass_through(kc, http):
    _, state = kc
    state["resp"] = _Resp(400, {"error": "unauthorized_client", "error_description": "Client not enabled for service accounts"})
    r = http.get(URL, headers=_basic())
    assert r.status_code == 400
    assert "service accounts" in r.json()["detail"]


def test_network_error_is_500_without_secret(monkeypatch, http):
    def boom(*a, **k):
        raise RuntimeError(f"connection failed, secret={SECRET}")

    monkeypatch.setattr(kc_client.requests, "post", boom)
    r = http.get(URL, headers=_basic())
    assert r.status_code == 500
    assert SECRET not in r.text


def test_missing_or_empty_credentials_is_401_basic(kc, http):
    sent, _ = kc
    for headers in ({}, _basic(pw=""), _basic(user="")):
        r = http.get(URL, headers=headers)
        assert r.status_code == 401
        assert r.headers["www-authenticate"].startswith("Basic")
    assert sent == []  # Keycloak is never called without both values


def test_secret_and_token_not_logged(kc, http, caplog):
    with caplog.at_level(logging.DEBUG):
        http.get(URL, headers=_basic())
    assert SECRET not in caplog.text
    assert TOKEN not in caplog.text


def test_openapi_lists_route_under_client_with_basic_auth():
    op = app.openapi()["paths"][URL]["get"]
    assert op["tags"] == ["Client"]
    schemes = app.openapi()["components"]["securitySchemes"]
    assert any(v.get("scheme") == "basic" for v in schemes.values())
