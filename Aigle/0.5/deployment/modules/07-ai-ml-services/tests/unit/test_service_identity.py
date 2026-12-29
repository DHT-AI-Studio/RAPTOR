"""Module 07 creates its own Keycloak client (svc-07-aiml) at startup via raptor-keycloak-api.

Loads service_identity.py directly (it only needs `requests`); raptor-keycloak-api is faked.
"""
import importlib.util
import re
import stat
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

_SRC = Path(__file__).resolve().parents[2] / "src" / "api" / "service_identity.py"
_spec = importlib.util.spec_from_file_location("service_identity", _SRC)
si = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(si)

API = "http://raptor-keycloak-api:8800"
ADMIN_PW = "admin-password-xyz"
ADMIN_TOKEN = "admin.jwt.token"
CLIENT_TOKEN = "client.jwt.token"


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    for name in ("SERVICE_AUTH_CLIENT_ID", "SERVICE_AUTH_CLIENT_SECRET", "KEYCLOAK_API_URL", "KEYCLOAK_REALM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SERVICE_AUTH_SECRET_FILE", str(tmp_path / "svc" / "client-secret"))
    monkeypatch.setenv("PERMANENT_MASTER_ADMIN_USER", "dhtsolution")
    monkeypatch.setenv("PERMANENT_ADMIN_PASSWORD", ADMIN_PW)
    return tmp_path


def _resp(status, body=None):
    r = MagicMock()
    r.status_code = status
    r.json.return_value = body if body is not None else {}
    r.text = ""
    r.raise_for_status.side_effect = None if status < 400 else si.requests.HTTPError(str(status))
    return r


class _Keycloak:
    """Fake raptor-keycloak-api: admin login, POST /client, GET /client/token."""

    def __init__(self, create=201, token=200, down=0):
        self.create_status, self.token_status, self.down = create, token, down
        self.calls, self.secret_at_create = [], None

    def post(self, url, **kw):
        self.calls.append(("POST", url, kw))
        if self.down > 0:
            self.down -= 1
            raise si.requests.ConnectionError(f"refused {kw.get('json', {})}")
        if url.endswith("/SSO/login"):
            return _resp(200, ADMIN_TOKEN)  # the endpoint returns the bare token string
        assert url.endswith("/admin/keycloak/client")
        self.secret_at_create = si.secret_file().read_text() if si.secret_file().exists() else None
        return _resp(self.create_status, {"detail": "Client svc-07-aiml already exists"} if self.create_status == 409 else {})

    def get(self, url, **kw):
        self.calls.append(("GET", url, kw))
        return _resp(self.token_status, {"access_token": CLIENT_TOKEN, "expires_in": 300}
                     if self.token_status == 200 else {"detail": "Invalid client credentials"})


@pytest.fixture
def kc(monkeypatch):
    k = _Keycloak()
    monkeypatch.setattr(si.requests, "post", k.post)
    monkeypatch.setattr(si.requests, "get", k.get)
    return k


def test_defaults_and_token_url():
    assert si.client_id() == "svc-07-aiml"
    assert si.token_url() == f"{API}/admin/keycloak/client/token?realm_name=dhtsolution"


def test_creates_client_with_generated_secret_stored_before_the_post(kc):
    assert si.ensure_client(attempts=1) is True
    login, create, check = kc.calls
    assert login[1] == f"{API}/SSO/login"
    assert login[2]["data"] == {"username": "dhtsolution", "password": ADMIN_PW,
                                "realm_name": "master", "client_id": "admin-cli"}
    assert create[1] == f"{API}/admin/keycloak/client"
    assert create[2]["headers"] == {"Authorization": f"Bearer {ADMIN_TOKEN}"}
    secret = create[2]["json"]["client_secret"]
    assert create[2]["json"]["client_id"] == "svc-07-aiml"
    assert re.fullmatch(r"[0-9a-f]{64}", secret)
    assert kc.secret_at_create == secret  # already on disk when Keycloak was asked to store it
    assert check[1] == si.token_url() and check[2]["auth"] == ("svc-07-aiml", secret)


def test_secret_file_is_private():
    kc_secret = si.generate_secret()
    si._persist(kc_secret)
    path = si.secret_file()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_existing_client_409_is_fine_and_secret_is_reused(kc):
    si._persist("a" * 64)
    kc.create_status = 409
    assert si.ensure_client(attempts=1) is True
    assert kc.calls[1][2]["json"]["client_secret"] == "a" * 64
    assert si.secret_file().read_text() == "a" * 64


def test_secret_precedence_env_then_file_then_generated(monkeypatch):
    assert si.client_secret() == ""
    si._persist("from-file")
    assert si.client_secret() == "from-file"
    monkeypatch.setenv("SERVICE_AUTH_CLIENT_SECRET", "from-env")
    assert si.client_secret() == "from-env"
    assert si._ensure_secret() == "from-env"  # nothing generated or written over it
    assert si.secret_file().read_text() == "from-file"


def test_generate_secret_uses_openssl_and_falls_back(monkeypatch):
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="b" * 64 + "\n")

    monkeypatch.setattr(si.subprocess, "run", fake_run)
    assert si.generate_secret() == "b" * 64
    assert calls == [["openssl", "rand", "-hex", "32"]]

    def missing(cmd, **kw):
        raise FileNotFoundError("openssl")

    monkeypatch.setattr(si.subprocess, "run", missing)
    assert re.fullmatch(r"[0-9a-f]{64}", si.generate_secret())

    monkeypatch.setattr(si.subprocess, "run", lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="junk"))
    assert re.fullmatch(r"[0-9a-f]{64}", si.generate_secret())


def test_retries_while_keycloak_api_is_down_then_succeeds(kc):
    kc.down = 3
    sleeps = []
    assert si.ensure_client(attempts=5, delay=7, sleep=sleeps.append) is True
    assert sleeps == [7, 7, 7]
    secrets_sent = {c[2]["json"]["client_secret"] for c in kc.calls if c[1].endswith("/admin/keycloak/client")}
    assert len(secrets_sent) == 1  # the same secret on every attempt


def test_gives_up_fail_open_after_the_attempts(kc, caplog):
    kc.down = 99
    with caplog.at_level("WARNING", logger=si.logger.name):
        assert si.ensure_client(attempts=3, delay=0, sleep=lambda s: None) is False
    assert "giving up" in caplog.text


def test_no_admin_credentials_means_no_network_calls(kc, monkeypatch):
    monkeypatch.delenv("PERMANENT_ADMIN_PASSWORD")
    assert si.ensure_client(attempts=1) is False
    assert kc.calls == []
    assert not si.secret_file().exists()


def test_unwritable_secret_location_refuses_to_create_the_client(kc, monkeypatch, caplog):
    monkeypatch.setenv("SERVICE_AUTH_SECRET_FILE", "/proc/nope/client-secret")
    with caplog.at_level("ERROR", logger=si.logger.name):
        assert si.ensure_client(attempts=1) is False
    assert kc.calls == []  # a secret Keycloak holds but we can't keep would be unrecoverable
    assert "writable volume" in caplog.text


def test_wrong_stored_secret_logs_the_fix(kc, caplog):
    kc.create_status, kc.token_status = 409, 401
    si._persist("c" * 64)
    with caplog.at_level("ERROR", logger=si.logger.name):
        assert si.ensure_client(attempts=1) is False
    assert "delete the client svc-07-aiml" in caplog.text
    assert "SERVICE_AUTH_CLIENT_SECRET" in caplog.text


def test_admin_login_failure_is_retried_and_fail_open(monkeypatch):
    def post(url, **kw):
        return _resp(401, {"detail": "Invalid user credentials"})

    monkeypatch.setattr(si.requests, "post", post)
    assert si.ensure_client(attempts=2, delay=0, sleep=lambda s: None) is False


def test_secrets_and_tokens_are_never_logged(kc, caplog):
    with caplog.at_level("DEBUG", logger=si.logger.name):
        kc.down = 1
        si.ensure_client(attempts=3, delay=0, sleep=lambda s: None)
    secret = si.secret_file().read_text()
    for forbidden in (ADMIN_PW, ADMIN_TOKEN, CLIENT_TOKEN, secret):
        assert forbidden not in caplog.text


def test_debug_logging_is_opt_in(monkeypatch):
    import logging
    lg = si.logger
    old = (lg.level, list(lg.handlers), lg.propagate)
    try:
        monkeypatch.setenv("GUARDRAIL_LOG_LEVEL", "DEBUG")
        si._configure_debug_logging()
        si._configure_debug_logging()
        assert lg.level == logging.DEBUG
        assert sum(getattr(h, "_service_identity", False) for h in lg.handlers) == 1
    finally:
        lg.handlers[:] = old[1]
        lg.setLevel(old[0])
        lg.propagate = old[2]
