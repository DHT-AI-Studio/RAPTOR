"""VIE01-426: the realm (and therefore which JWKS gets trusted) and the expected issuer all
come from this service's own configuration, never from the token's own claims.

Run from the 34-realtime-audio/ directory:
    python -m pytest tests/unit/test_auth.py -v
"""
from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from typing import ClassVar

import jwt
import pytest
from app.auth import KeyProvider
from app.config import Settings
from app.errors import ServiceError
from cryptography.hazmat.primitives.asymmetric import rsa
from jwt.algorithms import RSAAlgorithm

_SETTINGS = Settings(
    keycloak_url="http://kc-internal:8080",
    keycloak_public_url="https://raptor.example:8443",
    keycloak_realm="dhtsolution",
)


def _keypair():
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    return key, key.public_key()


def _jwk(public_key) -> dict:
    jwk = json.loads(RSAAlgorithm.to_jwk(public_key))
    jwk.update(use="sig", kty="RSA")
    return jwk


def _token(private_key, **claims) -> str:
    payload = {
        "iss": f"{_SETTINGS.keycloak_public_url}/realms/{_SETTINGS.keycloak_realm}",
        "sub": "u-1",
        "exp": int(time.time()) + 3600,
        **claims,
    }
    return jwt.encode(payload, private_key, algorithm="RS256")


class _Resp:
    def __init__(self, keys: list[dict]):
        self._keys = keys

    def raise_for_status(self):
        pass

    def json(self):
        return {"keys": self._keys}


class _FakeAsyncClient:
    keys: ClassVar[list[dict]] = []
    last_url: ClassVar[str | None] = None

    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url, *a, **kw):
        type(self).last_url = url
        return _Resp(type(self).keys)

    @classmethod
    def configure(cls, keys: list[dict]):
        cls.keys = keys
        cls.last_url = None


@pytest.fixture(autouse=True)
def _patch_client(monkeypatch):
    import app.auth as auth_module

    monkeypatch.setattr(auth_module.httpx, "AsyncClient", _FakeAsyncClient)


def test_token_verifies_against_the_configured_realms_jwks():
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub)])
    provider = KeyProvider(_SETTINGS)
    token = _token(priv)

    claims = asyncio.run(provider.verify(token))

    assert claims["sub"] == "u-1"
    assert "/realms/dhtsolution/" in _FakeAsyncClient.last_url


def test_jwks_fetch_uses_the_configured_realm_never_the_tokens_claimed_one():
    """A token naming a different realm in iss must not change which realm's JWKS this
    service fetches from -- the fetch URL is built purely from settings.keycloak_realm."""
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub)])
    provider = KeyProvider(_SETTINGS)
    token = _token(priv, iss="https://raptor.example:8443/realms/some-other-realm")

    with pytest.raises(ServiceError):
        asyncio.run(provider.verify(token))

    assert "/realms/dhtsolution/" in _FakeAsyncClient.last_url
    assert "some-other-realm" not in _FakeAsyncClient.last_url


def test_wrong_issuer_is_rejected_even_with_a_genuinely_fetched_key():
    """A token signed by a key this service really fetched from its one configured realm must
    still be rejected if its iss doesn't match the expected issuer."""
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub)])
    provider = KeyProvider(_SETTINGS)
    token = _token(priv, iss="https://raptor.example:8443/realms/some-other-realm")

    with pytest.raises(ServiceError) as exc:
        asyncio.run(provider.verify(token))
    assert exc.value.status_code == 401


def test_wrong_audience_is_rejected_when_an_audience_is_configured():
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub)])
    settings = replace(_SETTINGS, jwt_audience="raptor")
    provider = KeyProvider(settings)
    token = _token(priv, aud="some-other-client")

    with pytest.raises(ServiceError) as exc:
        asyncio.run(provider.verify(token))
    assert exc.value.status_code == 401


def test_expired_token_is_rejected():
    priv, pub = _keypair()
    _FakeAsyncClient.configure([_jwk(pub)])
    provider = KeyProvider(_SETTINGS)
    token = _token(priv, exp=0)

    with pytest.raises(ServiceError) as exc:
        asyncio.run(provider.verify(token))
    assert exc.value.status_code == 401


def test_static_pem_key_path_skips_issuer_pinning():
    """The RT_JWT_PUBLIC_KEY fixed-key path (deployments/tests without Keycloak) has no realm
    to pin an issuer to -- same behavior as before VIE01-426, unaffected by this fix."""
    from cryptography.hazmat.primitives import serialization

    priv, pub = _keypair()
    pem = pub.public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    settings = replace(_SETTINGS, jwt_public_key=pem)
    provider = KeyProvider(settings)
    token = _token(priv, iss="http://anything/realms/whatever")

    claims = asyncio.run(provider.verify(token))
    assert claims["sub"] == "u-1"
