"""
VIE01-427: JWKS verification must be async (no blocking call on the event loop), cached per
realm+kid (not "whichever key came first"), and must not let an unknown kid force unlimited
refetches against Keycloak.

VIE01-426: the realm (and therefore which JWKS gets trusted) and the expected issuer/audience
all come from this gateway's own configuration, never from the token's own claims.

Run from the 13-api-services/ directory:
    python -m pytest tests/unit/test_security.py -v
"""
import asyncio
import json
import os
import sys
import time
from typing import ClassVar

os.environ.setdefault("GATEWAY_AUTH_SERVICE_URL", "http://localhost:8800")
os.environ.setdefault("GATEWAY_KEYCLOAK_URL", "http://localhost:8080")
os.environ.setdefault("GATEWAY_KEYCLOAK_PUBLIC_URL", "https://raptor.example:8443")
os.environ.setdefault("GATEWAY_KEYCLOAK_REALM", "dhtsolution")
os.environ.setdefault("GATEWAY_KEYCLOAK_CLIENT_ID", "raptor")
os.environ.setdefault("GATEWAY_KAFKA_BOOTSTRAP_SERVERS", '["localhost:9092"]')
os.environ.setdefault("GATEWAY_KAFKA_TOPICS", '{"document": "document-processing-requests"}')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import jwt
import pytest
from app.core import security
from app.core.config import Settings
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

_ISS = "https://raptor.example:8443/realms/dhtsolution"

# get_settings() is lru_cache'd at module scope, so whichever test file some other test file
# happens to import first can lock in stale keycloak_public_url/realm/client_id before this
# file's own os.environ.setdefault calls above ever run. Build and inject a fixed Settings
# instance instead of relying on the shared cache picking up these env vars at all.
_TEST_SETTINGS = Settings()


def _keypair():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return private_key, private_key.public_key()


def _jwk(public_key, kid: str) -> dict:
    jwk = json.loads(RSAAlgorithm.to_jwk(public_key))
    jwk.update(kid=kid, use="sig", kty="RSA")
    return jwk


def _token(private_key, kid: str, **claims) -> str:
    payload = {"iss": _ISS, "sub": "u-1", "aud": "raptor", "exp": int(time.time()) + 3600, **claims}
    return jwt.encode(payload, private_key, algorithm="RS256", headers={"kid": kid})


class _Resp:
    def __init__(self, keys: list[dict]):
        self._keys = keys

    def raise_for_status(self):
        pass

    def json(self):
        return {"keys": self._keys}


class _FakeAsyncClient:
    """Patches security.httpx.AsyncClient at module scope -- security.py constructs one itself
    (same pattern check_uma_permission already uses), so there is no client object to inject."""

    calls: ClassVar[int] = 0
    keys: ClassVar[list[dict]] = []
    last_url: ClassVar[str | None] = None

    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, *a, **kw):
        type(self).calls += 1
        type(self).last_url = url
        return _Resp(type(self).keys)

    @classmethod
    def configure(cls, keys: list[dict]):
        cls.calls = 0
        cls.keys = keys
        cls.last_url = None


class _FakeRequest:
    def __init__(self, token: str | None):
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}


@pytest.fixture(autouse=True)
def _clear_cache(monkeypatch):
    security.reset_jwks_cache()
    monkeypatch.setattr(security.httpx, "AsyncClient", _FakeAsyncClient)
    monkeypatch.setattr(security, "get_settings", lambda: _TEST_SETTINGS)
    yield
    security.reset_jwks_cache()


def test_token_verifies_against_the_matching_kid():
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub, "key-1")])
    token = _token(priv, "key-1")

    claims = asyncio.run(security.verify_jwt(_FakeRequest(token)))

    assert claims["sub"] == "u-1"
    assert _FakeAsyncClient.calls == 1


def test_a_cached_kid_never_refetches():
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub, "key-1")])
    token = _token(priv, "key-1")

    asyncio.run(security.verify_jwt(_FakeRequest(token)))
    asyncio.run(security.verify_jwt(_FakeRequest(_token(priv, "key-1"))))

    assert _FakeAsyncClient.calls == 1


def test_either_of_two_rotated_keys_verifies():
    """Keycloak can publish two active keys during a rotation window -- a token signed by
    either one must verify, not just whichever key the cache happened to see first."""
    priv1, pub1 = _keypair()
    priv2, pub2 = _keypair()
    _FakeAsyncClient.configure([_jwk(pub1, "key-1"), _jwk(pub2, "key-2")])

    claims1 = asyncio.run(security.verify_jwt(_FakeRequest(_token(priv1, "key-1"))))
    claims2 = asyncio.run(security.verify_jwt(_FakeRequest(_token(priv2, "key-2"))))

    assert claims1["sub"] == claims2["sub"] == "u-1"
    assert _FakeAsyncClient.calls == 1  # both kids came from the same fetch


def test_an_unknown_kid_right_after_a_fetch_does_not_refetch():
    """A forged kid (or a real rotation Keycloak hasn't published yet) must not force a
    second Keycloak call within the refetch-throttle window."""
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub, "key-1")])
    forged = _token(priv, "no-such-kid")

    for _ in range(3):
        with pytest.raises(security.AuthenticationError) as exc:
            asyncio.run(security.verify_jwt(_FakeRequest(forged)))
        assert exc.value.status_code == 401

    assert _FakeAsyncClient.calls == 1  # one fetch for the first attempt; the rest were throttled


def test_a_forged_token_cannot_replace_the_cached_key():
    """A token claiming a kid that IS cached, but signed by a different key, must fail
    signature verification -- the cache can't be poisoned by presenting a known kid."""
    _real_priv, real_pub = _keypair()
    attacker_priv, _ = _keypair()
    _FakeAsyncClient.configure([_jwk(real_pub, "key-1")])

    forged = _token(attacker_priv, "key-1")  # same kid, wrong private key
    with pytest.raises(security.AuthenticationError) as exc:
        asyncio.run(security.verify_jwt(_FakeRequest(forged)))
    assert exc.value.status_code == 401
    assert exc.value.headers == {"WWW-Authenticate": "Bearer"}


def test_expired_token_is_401():
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub, "key-1")])
    token = _token(priv, "key-1", exp=0)

    with pytest.raises(security.AuthenticationError) as exc:
        asyncio.run(security.verify_jwt(_FakeRequest(token)))
    assert exc.value.status_code == 401


def test_garbage_bearer_is_401_before_any_keycloak_call():
    _FakeAsyncClient.configure([])
    with pytest.raises(security.AuthenticationError) as exc:
        asyncio.run(security.verify_jwt(_FakeRequest("not-a-real-token")))
    assert exc.value.status_code == 401
    assert _FakeAsyncClient.calls == 0


def test_401_carries_a_bearer_challenge():
    _FakeAsyncClient.configure([])
    with pytest.raises(security.AuthenticationError) as exc:
        asyncio.run(security.verify_jwt(_FakeRequest(None)))
    assert exc.value.status_code == 401
    assert exc.value.headers == {"WWW-Authenticate": "Bearer"}


def test_concurrent_requests_for_the_same_unknown_kid_only_fetch_once():
    """A burst of requests that all miss the cache at the same time shouldn't each trigger
    their own Keycloak round trip."""
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub, "key-1")])
    token = _token(priv, "key-1")

    async def _run():
        await asyncio.gather(*[security.verify_jwt(_FakeRequest(token)) for _ in range(5)])

    asyncio.run(_run())
    assert _FakeAsyncClient.calls == 1


# VIE01-426: realm/issuer/audience are pinned to this gateway's own configuration, never
# derived from the token under verification.

def test_wrong_issuer_is_rejected_even_with_a_genuinely_cached_key():
    """A token signed by a key this gateway really has cached (so kid lookup and signature
    both succeed) must still be rejected if its iss doesn't match the one configured issuer --
    otherwise any realm sharing a Keycloak instance with us could impersonate ours."""
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub, "key-1")])
    token = _token(priv, "key-1", iss="https://raptor.example:8443/realms/some-other-realm")

    with pytest.raises(security.AuthenticationError) as exc:
        asyncio.run(security.verify_jwt(_FakeRequest(token)))
    assert exc.value.status_code == 401


def test_wrong_audience_is_rejected():
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub, "key-1")])
    token = _token(priv, "key-1", aud="some-other-client")

    with pytest.raises(security.AuthenticationError) as exc:
        asyncio.run(security.verify_jwt(_FakeRequest(token)))
    assert exc.value.status_code == 401


def test_jwks_url_is_built_from_config_not_from_the_tokens_claimed_realm():
    """A token claiming an attacker-chosen realm in iss must not change which realm's JWKS
    this gateway fetches -- the realm in the fetch URL always comes from GATEWAY_KEYCLOAK_REALM."""
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub, "key-1")])
    token = _token(priv, "key-1", iss="https://raptor.example:8443/realms/some-other-realm")

    with pytest.raises(security.AuthenticationError):
        asyncio.run(security.verify_jwt(_FakeRequest(token)))

    assert "/realms/dhtsolution/" in _FakeAsyncClient.last_url
    assert "some-other-realm" not in _FakeAsyncClient.last_url


# --- VIE01-442: the UMA check answers 401 "log in again" or 403 "not allowed", in fixed words ---


class _UmaResp:
    def __init__(self, status_code: int, text: str = ""):
        self.status_code = status_code
        self.text = text


def _fake_uma(monkeypatch, *, status_code: int | None = None, text: str = "", error: Exception | None = None):
    class _Client(_FakeAsyncClient):
        async def get(self, url, *a, **kw):
            if error is not None:
                raise error
            return _UmaResp(status_code, text)

    monkeypatch.setattr(security.httpx, "AsyncClient", _Client)


def _uma_error(monkeypatch, **kw) -> security.AuthenticationError:
    _fake_uma(monkeypatch, **kw)
    with pytest.raises(security.AuthenticationError) as exc:
        asyncio.run(security.check_uma_permission("tok", "/api/0.5/x"))
    return exc.value


def test_uma_allowed_returns_quietly(monkeypatch):
    _fake_uma(monkeypatch, status_code=200)
    asyncio.run(security.check_uma_permission("tok", "/api/0.5/x"))


def test_uma_dead_session_is_401_with_a_challenge(monkeypatch):
    err = _uma_error(monkeypatch, status_code=401, text='{"detail":"Invalid bearer token"}')
    assert err.status_code == 401
    assert err.headers == {"WWW-Authenticate": "Bearer"}
    assert "Invalid bearer token" not in err.detail


@pytest.mark.parametrize("keycloak_text", ['{"detail":"not_authorized"}', '{"detail":"Invalid bearer token"}', "", "not json"])
def test_uma_403_is_always_403_whatever_keycloak_wrote(monkeypatch, keycloak_text):
    """Before VIE01-442 a 403 whose text matched none of a keyword list became 401 'Session expired'."""
    err = _uma_error(monkeypatch, status_code=403, text=keycloak_text)
    assert err.status_code == 403
    assert err.detail == "You do not have permission to access this resource"


def test_uma_auth_service_error_is_502_without_its_text(monkeypatch):
    err = _uma_error(monkeypatch, status_code=500, text="java.lang.NullPointerException at ...")
    assert err.status_code == 502
    assert "java" not in err.detail


def test_uma_auth_service_unreachable_is_503_without_the_exception(monkeypatch):
    err = _uma_error(monkeypatch, error=OSError("connect to 10.0.0.5:8800 refused"))
    assert err.status_code == 503
    assert "10.0.0.5" not in err.detail


def test_unparseable_token_does_not_echo_the_parser():
    with pytest.raises(security.AuthenticationError) as exc:
        asyncio.run(security.verify_jwt(_FakeRequest("not.a.jwt")))
    assert exc.value.status_code == 401
    assert exc.value.detail == "Invalid token"


# --- the UMA check reuses one pooled client and retries a transient failure once ---


def _uma_sequence(monkeypatch, outcomes):
    calls, clients = [], []

    class _Client(_FakeAsyncClient):
        def __init__(self, *a, **kw):
            clients.append(self)

        async def get(self, url, *a, **kw):
            calls.append(url)
            o = outcomes[len(calls) - 1]
            if isinstance(o, Exception):
                raise o
            return _UmaResp(o)

    monkeypatch.setattr(security.httpx, "AsyncClient", _Client)
    monkeypatch.setattr(security, "_UMA_RETRY_DELAY", 0)
    return calls, clients


def test_uma_dns_failure_then_success_is_allowed(monkeypatch):
    calls, _ = _uma_sequence(monkeypatch, [security.httpx.ConnectError("[Errno -3] Temporary failure in name resolution"), 200])
    asyncio.run(security.check_uma_permission("tok", "/api/0.5/x"))
    assert len(calls) == 2


def test_uma_stale_pooled_connection_is_retried(monkeypatch):
    calls, _ = _uma_sequence(monkeypatch, [security.httpx.RemoteProtocolError("Server disconnected"), 200])
    asyncio.run(security.check_uma_permission("tok", "/api/0.5/x"))
    assert len(calls) == 2


def test_uma_two_transient_failures_stay_503(monkeypatch):
    calls, _ = _uma_sequence(monkeypatch, [security.httpx.ConnectError("x"), security.httpx.ConnectError("x")])
    with pytest.raises(security.AuthenticationError) as exc:
        asyncio.run(security.check_uma_permission("tok", "/api/0.5/x"))
    assert exc.value.status_code == 503
    assert len(calls) == 2


def test_uma_read_timeout_is_not_retried(monkeypatch):
    calls, _ = _uma_sequence(monkeypatch, [security.httpx.ReadTimeout("x"), 200])
    with pytest.raises(security.AuthenticationError) as exc:
        asyncio.run(security.check_uma_permission("tok", "/api/0.5/x"))
    assert exc.value.status_code == 503
    assert len(calls) == 1


def test_uma_refusal_is_not_retried(monkeypatch):
    calls, _ = _uma_sequence(monkeypatch, [403, 200])
    with pytest.raises(security.AuthenticationError) as exc:
        asyncio.run(security.check_uma_permission("tok", "/api/0.5/x"))
    assert exc.value.status_code == 403
    assert len(calls) == 1


def test_uma_client_is_reused_within_a_loop(monkeypatch):
    calls, clients = _uma_sequence(monkeypatch, [200, 200, 200])

    async def _three():
        for _ in range(3):
            await security.check_uma_permission("tok", "/api/0.5/x")

    asyncio.run(_three())
    assert len(calls) == 3
    assert len(clients) == 1
