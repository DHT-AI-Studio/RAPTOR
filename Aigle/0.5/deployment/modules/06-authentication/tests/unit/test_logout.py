"""
BF05-13 / VIE01-438: POST /SSO/logout works with the bearer header alone -- the realm is
settings.KEYCLOAK_REALM, never a cookie -- and never echoes what Keycloak said; POST /SSO/login
sets no cookies.

Keycloak is faked by replacing KeycloakUser.user_logout.

Run from the 06-authentication/ directory:
    python -m pytest tests/unit/test_logout.py -v
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.core.config import settings
from app.routers import login
from fastapi import FastAPI
from fastapi.testclient import TestClient

app = FastAPI()
app.include_router(login.router, prefix="/SSO")
client = TestClient(app)
AUTH = {"Authorization": "Bearer tok"}


class _Resp:
    def __init__(self, status_code, text=""):
        self.status_code = status_code
        self.text = text


@pytest.fixture
def keycloak(monkeypatch):
    calls = []

    def fake(token, realm_name):
        calls.append((token, realm_name))
        if isinstance(fake.reply, Exception):
            raise fake.reply
        return fake.reply
    fake.reply = _Resp(204)
    monkeypatch.setattr(login.KeycloakUser, "user_logout", staticmethod(fake))
    return fake, calls


def test_logout_needs_only_the_bearer_header(keycloak):
    _, calls = keycloak
    r = client.post("/SSO/logout", headers=AUTH)
    assert r.status_code == 200
    assert calls == [("tok", settings.KEYCLOAK_REALM)]


def test_a_realm_cookie_is_ignored(keycloak):
    _, calls = keycloak
    r = client.post("/SSO/logout", headers=AUTH, cookies={"realm_name": "master"})
    assert r.status_code == 200
    assert calls == [("tok", settings.KEYCLOAK_REALM)]


def test_a_token_keycloak_refuses_is_401(keycloak):
    fake, _ = keycloak
    fake.reply = ValueError("Invalid or expired token: 401")
    r = client.post("/SSO/logout", headers=AUTH)
    assert r.status_code == 401 and r.headers["www-authenticate"] == "Bearer"


def test_keycloak_errors_are_not_echoed(keycloak):
    fake, _ = keycloak
    fake.reply = _Resp(404, "user 1234 not found in realm, Traceback ...")
    r = client.post("/SSO/logout", headers=AUTH)
    assert r.status_code == 404 and "Traceback" not in r.text and "1234" not in r.text

    fake.reply = RuntimeError("connection to 10.0.0.5 refused")
    r = client.post("/SSO/logout", headers=AUTH)
    assert r.status_code == 500 and "10.0.0.5" not in r.text


def test_no_token_is_refused(keycloak):
    _, calls = keycloak
    assert client.post("/SSO/logout").status_code in (401, 403)
    assert calls == []


def test_login_sets_no_cookies(monkeypatch):
    class _Ok:
        status_code = 200

        @staticmethod
        def json():
            return {"access_token": "tok-123"}
    monkeypatch.setattr(login.KeycloakUser, "user_login_secret_client", staticmethod(lambda **kw: _Ok()))
    r = client.post("/SSO/login", data={"username": "u", "password": "p"})
    assert r.status_code == 200 and r.json() == "tok-123"
    assert r.headers.get_list("set-cookie") == []
