"""
BF05-6 / VIE01-431: /admin/maintenance/* X-Internal-Token check, through the
whole gateway app (every middleware, including the ingress header strip that
keeps X-Internal-Token only on this path) -- not by calling the dependency.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_internal_token.py -v
"""
import os
import sys

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"default": "default-topic"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import pytest
from app.core.config import Settings, get_settings
from app.main import app
from fastapi.testclient import TestClient
from pydantic import ValidationError

SECRET = "s3cret-maintenance-token"
STATUS = "/admin/maintenance/status"


class _FakeRedis:
    async def exists(self, key):
        return 0


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(get_settings(), "maintenance_enabled", True)
    monkeypatch.setattr(get_settings(), "internal_admin_token", SECRET)
    monkeypatch.setattr(app.state, "redis_client", _FakeRedis(), raising=False)
    return TestClient(app, raise_server_exceptions=False)


def _get(client, token=None):
    headers = {} if token is None else {"X-Internal-Token": token}
    return client.get(STATUS, headers=headers)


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
    assert resp.json() == {"enabled": False}


def test_empty_secret_rejects_even_an_empty_header(client, monkeypatch):
    # The original bug: secret "" and header "" compared equal.
    monkeypatch.setattr(get_settings(), "internal_admin_token", "")
    assert _get(client, "").status_code == 401
    assert _get(client).status_code == 401
    assert _get(client, "anything").status_code == 401


def test_maintenance_off_is_404_whatever_the_token(client, monkeypatch):
    monkeypatch.setattr(get_settings(), "maintenance_enabled", False)
    for token in (None, "", SECRET):
        assert _get(client, token).status_code == 404
    assert client.post("/admin/maintenance/enable", headers={"X-Internal-Token": SECRET}).status_code == 404


@pytest.mark.parametrize("secret", ["", "   "])
def test_startup_fails_with_maintenance_on_and_no_secret(secret):
    with pytest.raises(ValidationError, match="GATEWAY_INTERNAL_ADMIN_TOKEN"):
        Settings(maintenance_enabled=True, internal_admin_token=secret)


def test_startup_ok_with_maintenance_off_and_no_secret():
    assert Settings(maintenance_enabled=False, internal_admin_token="").maintenance_enabled is False
