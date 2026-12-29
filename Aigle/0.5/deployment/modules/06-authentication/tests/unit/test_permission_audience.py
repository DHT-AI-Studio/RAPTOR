"""
The UMA permission check asks the resource server (KEYCLOAK_CLIENT_ID), not the token's azp.

A token from the public raptor-mcp client (MCP OAuth login, docs/MCP_OAUTH_REQUIREMENTS.md) has
azp=raptor-mcp. That client has no authorization services, so a UMA request with audience=raptor-mcp
gets a 500 from Keycloak, and every MCP call was refused (seen on Keycloak 26.6: the same token is
allowed with audience=raptor). Keycloak is faked here; the fake async client records what would
be sent.

Run from the 06-authentication/ directory:
    python -m pytest tests/unit/test_permission_audience.py -v
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import jwt
import pytest
from app.core.config import settings
from app.core.security import APIsecurity
from app.routers.auth import permission
from fastapi.security import HTTPAuthorizationCredentials


class _Resp:
    def __init__(self, status_code):
        self.status_code = status_code
        self.text = ""

    def json(self):
        return {}


class _FakeAsyncClient:
    """Stands in for app.state.http_client; records every POST like the old fake_post did."""

    def __init__(self, sent: list):
        self._sent = sent

    async def post(self, url, data, headers, timeout):
        self._sent.append({"url": url, **data})
        return _Resp(200 if data["audience"] == settings.KEYCLOAK_CLIENT_ID else 500)


class _Req:
    """Minimal stand-in for FastAPI's Request: only .app.state.http_client is read."""

    def __init__(self, client):
        class _State:
            http_client = client

        class _App:
            state = _State()

        self.app = _App()


def _token(azp: str) -> HTTPAuthorizationCredentials:
    claims = {"iss": "https://raptor.example:8443/realms/dhtsolution", "azp": azp, "sub": "u-1"}
    return HTTPAuthorizationCredentials(scheme="Bearer", credentials=jwt.encode(claims, "x", algorithm="HS256"))


@pytest.fixture
def uma():
    sent: list = []
    return sent


@pytest.mark.parametrize("azp", ["raptor-mcp", "raptor"])
def test_permission_endpoint_asks_the_resource_server(uma, azp):
    req = _Req(_FakeAsyncClient(uma))
    assert asyncio.run(permission(request=req, request_path="/api/0.5/mcp", token=_token(azp))) == {"message": "Permission granted"}
    assert uma[0]["audience"] == settings.KEYCLOAK_CLIENT_ID == "raptor"
    assert uma[0]["permission"] == "/api/0.5/mcp"
    assert uma[0]["url"].endswith("/realms/dhtsolution/protocol/openid-connect/token")


def test_the_api_dependency_asks_the_resource_server(uma):
    class _Req:
        class url:
            path = "/auth/whatever"

        class app:
            class state:
                http_client = _FakeAsyncClient(uma)
    asyncio.run(APIsecurity.authenticate(request=_Req(), token=_token("raptor-mcp")))
    assert uma[0]["audience"] == "raptor"


def test_realm_is_always_the_configured_one_never_the_tokens_own_iss():
    """VIE01-426: realm comes from settings.KEYCLOAK_REALM, never parsed from the token --
    a token naming a different (or garbage) realm in iss must not change which realm the UMA
    check is sent to. Module 13 has already verified the token's signature/issuer/audience
    before this handler ever sees it, so there is nothing left for this handler to validate on
    the token itself."""
    uma: list = []
    bad = HTTPAuthorizationCredentials(scheme="Bearer", credentials=jwt.encode({"iss": "https://attacker.example/realms/some-other-realm"}, "x", algorithm="HS256"))
    req = _Req(_FakeAsyncClient(uma))
    asyncio.run(permission(request=req, request_path="/api/0.5/mcp", token=bad))
    assert uma[0]["url"].endswith(f"/realms/{settings.KEYCLOAK_REALM}/protocol/openid-connect/token")


class _ErrResp(_Resp):
    def __init__(self, status_code, error):
        super().__init__(status_code)
        self._error = error

    def json(self):
        return {"error": self._error} if self._error else {}


@pytest.mark.parametrize(("keycloak_status", "error", "expected"), [
    (400, "invalid_grant", 401),     # Keycloak 26: dead/invalid token or ended session (seen live)
    (401, None, 401),
    (403, "access_denied", 403),
    (400, "invalid_resource", 403),
    (500, None, 502),                # Keycloak itself failed: not a permission denial
    (503, None, 502),
])
def test_a_dead_session_is_401_keycloak_failure_is_502_else_403(keycloak_status, error, expected):
    """VIE01-442: a token or session that is no longer valid is 401 and a Keycloak failure is 502,
    so the gateway can tell "log in again", "not allowed" and an outage apart by status alone."""
    from fastapi import HTTPException

    class _Fixed(_FakeAsyncClient):
        async def post(self, url, data, headers, timeout):
            return _ErrResp(keycloak_status, error)

    with pytest.raises(HTTPException) as exc:
        asyncio.run(permission(request=_Req(_Fixed([])), request_path="/api/0.5/x", token=_token("raptor")))
    assert exc.value.status_code == expected


@pytest.mark.parametrize("reply", [b"not json", b'["a list"]', b'"a string"'])
def test_a_reply_that_is_not_a_json_object_is_still_403(reply):
    """Keycloak answering with something other than a JSON object is handled, not a crash."""
    from fastapi import HTTPException

    class _Odd(_Resp):
        def __init__(self):
            super().__init__(403)
            self.text = reply.decode()

        def json(self):
            import json
            return json.loads(reply)

    class _Fixed(_FakeAsyncClient):
        async def post(self, url, data, headers, timeout):
            return _Odd()

    with pytest.raises(HTTPException) as exc:
        asyncio.run(permission(request=_Req(_Fixed([])), request_path="/api/0.5/x", token=_token("raptor")))
    assert exc.value.status_code == 403
