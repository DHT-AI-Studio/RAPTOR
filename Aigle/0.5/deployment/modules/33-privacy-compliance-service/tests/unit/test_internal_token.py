"""
BF05-6 / VIE01-431: X-Internal-Token check through the whole Module 33 app
(TestClient on app.main.app), using GET /processing-records -- a static
route behind require_internal_token that needs no database.

Run from the 33-privacy-compliance-service/ directory:
    python -m pytest tests/unit/test_internal_token.py -v
"""
import pytest
from app.core.config import Settings, settings
from app.main import app
from fastapi.testclient import TestClient
from pydantic import ValidationError

SECRET = "s3cret-gd-internal-token"
ROUTE = "/processing-records"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "internal_token", SECRET)
    return TestClient(app, raise_server_exceptions=False)  # no `with`: lifespan (Postgres etc.) not started


def _get(client, token=None):
    headers = {} if token is None else {"X-Internal-Token": token}
    return client.get(ROUTE, headers=headers)


def test_absent_token_is_401(client):
    assert _get(client).status_code == 401


def test_empty_token_is_401(client):
    assert _get(client, "").status_code == 401


@pytest.mark.parametrize("token", [
    " ",
    f" {SECRET}",
    f"{SECRET} ",
    f"Bearer {SECRET}",
    SECRET.upper(),
    SECRET[:-1],
    SECRET.encode() + b"\xc3\xa9",  # non-ASCII bytes on the wire
])
def test_malformed_token_is_401(client, token):
    assert _get(client, token).status_code == 401


def test_wrong_token_is_401(client):
    assert _get(client, "not-the-secret").status_code == 401


def test_correct_token_is_200(client):
    resp = _get(client, SECRET)
    assert resp.status_code == 200


def test_empty_secret_rejects_even_an_empty_header(client, monkeypatch):
    monkeypatch.setattr(settings, "internal_token", "")
    assert _get(client, "").status_code == 401
    assert _get(client).status_code == 401


@pytest.mark.parametrize("secret", ["", "   "])
def test_startup_fails_without_a_secret(secret, monkeypatch):
    monkeypatch.setenv("GD_INTERNAL_TOKEN", secret)
    with pytest.raises(ValidationError, match="GD_INTERNAL_TOKEN"):
        Settings()
