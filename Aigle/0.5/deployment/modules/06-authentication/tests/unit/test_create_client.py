"""
POST /admin/keycloak/client creates a confidential service-account client.

Keycloak is faked: requests.post records what would be sent.

Run from the 06-authentication/ directory:
    python -m pytest tests/unit/test_create_client.py -v
"""
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.keycloak import client as kc_client
from app.routers import clients
from app.schemas.clients import ClientCreateRequest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from pydantic import ValidationError

SECRET = "s3cr3t-value-0123456789"
TOKEN = HTTPAuthorizationCredentials(scheme="Bearer", credentials="admin-token")


class _Resp:
    def __init__(self, status_code, body=None, headers=None):
        self.status_code = status_code
        self._body = body if body is not None else {}
        self.headers = headers or {}
        self.text = ""

    def json(self):
        return self._body


@pytest.fixture
def kc(monkeypatch):
    sent = []
    state = {"resp": _Resp(201, headers={"Location": "http://kc/admin/realms/dhtsolution/clients/abc-123"})}

    def fake_post(url, headers, json, timeout):
        sent.append({"url": url, "headers": headers, "json": json})
        return state["resp"]

    monkeypatch.setattr(kc_client.requests, "post", fake_post)
    return sent, state


def _call(client_id="svc-new", secret=SECRET):
    body = ClientCreateRequest(client_id=client_id, client_secret=secret)
    return clients.create_client(body=body, realm_name="dhtsolution", token=TOKEN)


def test_payload_enables_client_authentication_and_service_account(kc):
    sent, _ = kc
    _call()
    req = sent[0]
    assert req["url"].endswith("/admin/realms/dhtsolution/clients")
    assert req["headers"]["Authorization"] == "Bearer admin-token"
    p = req["json"]
    assert p["clientId"] == "svc-new"
    assert p["secret"] == SECRET
    assert p["publicClient"] is False  # Client authentication ON
    assert p["serviceAccountsEnabled"] is True  # Service account roles ON
    assert p["standardFlowEnabled"] is False
    assert p["directAccessGrantsEnabled"] is False
    assert p["clientAuthenticatorType"] == "client-secret"


def test_201_returns_uuid_and_never_the_secret(kc):
    resp = _call()
    assert resp.status_code == 201
    text = resp.body.decode()
    assert '"id":"abc-123"' in text.replace(" ", "")
    assert "svc-new" in text
    assert SECRET not in text


@pytest.mark.parametrize("status", [401, 403, 409])
def test_keycloak_errors_pass_through(kc, status):
    _, state = kc
    state["resp"] = _Resp(status, {"errorMessage": "Client svc-new already exists"})
    with pytest.raises(HTTPException) as exc:
        _call()
    assert exc.value.status_code == status
    assert "svc-new" in exc.value.detail
    assert SECRET not in exc.value.detail


def test_unexpected_error_is_500_without_secret(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError(f"connection failed for secret {SECRET}")

    monkeypatch.setattr(kc_client.requests, "post", boom)
    with pytest.raises(HTTPException) as exc:
        _call()
    assert exc.value.status_code == 500
    assert SECRET not in exc.value.detail


def test_short_secret_and_empty_client_id_rejected():
    with pytest.raises(ValidationError):
        ClientCreateRequest(client_id="svc", client_secret="short")
    with pytest.raises(ValidationError):
        ClientCreateRequest(client_id="", client_secret=SECRET)


def test_secret_not_in_logs_or_repr(kc, caplog):
    with caplog.at_level(logging.DEBUG):
        _call()
    assert SECRET not in caplog.text
    assert SECRET not in repr(ClientCreateRequest(client_id="svc", client_secret=SECRET))


def test_route_registered_with_client_tag():
    from app.main import app

    op = app.openapi()["paths"]["/admin/keycloak/client"]["post"]
    assert op["tags"] == ["Client"]
    assert "Client" in [t["name"] for t in app.openapi_tags]
