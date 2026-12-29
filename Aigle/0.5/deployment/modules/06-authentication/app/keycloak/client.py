import threading
import time

import jwt
import requests

from app.core.config import settings


class KeycloakClient:
    @staticmethod
    def get_client_info(realm_name, admin_token, client_name):
        """Get client information. To get UUID: resp.json()[0]["id"]"""
        url = f"{settings.KEYCLOAK_URL}/admin/realms/{realm_name}/clients"
        headers = {"Authorization": f"Bearer {admin_token}"}
        params = {"clientId": client_name}
        return requests.get(url, headers=headers, params=params, timeout=5)

    @staticmethod
    def get_client_secret(realm_name, admin_token, client_name):
        """Get client secret. To get value: .json()["value"]"""
        client_uuid = KeycloakClient.get_client_info(realm_name, admin_token, client_name).json()[0]["id"]
        url = f"{settings.KEYCLOAK_URL}/admin/realms/{realm_name}/clients/{client_uuid}/client-secret"
        headers = {"Authorization": f"Bearer {admin_token}"}
        return requests.get(url, headers=headers, timeout=5)

    @staticmethod
    def create_client(realm_name, admin_token, client_id, client_secret):
        """Create a confidential service-account client (no browser/user flows).

        Client authentication ON (publicClient=false) and Service account roles
        ON (serviceAccountsEnabled=true). `client_secret` is a plain str; it is
        sent to Keycloak only and never logged.
        """
        url = f"{settings.KEYCLOAK_URL}/admin/realms/{realm_name}/clients"
        headers = {"Authorization": f"Bearer {admin_token}"}
        payload = {
            "clientId": client_id,
            "protocol": "openid-connect",
            "enabled": True,
            "publicClient": False,
            "clientAuthenticatorType": "client-secret",
            "secret": client_secret,
            "serviceAccountsEnabled": True,
            "standardFlowEnabled": False,
            "directAccessGrantsEnabled": False,
            "implicitFlowEnabled": False,
        }
        return requests.post(url, headers=headers, json=payload, timeout=10)

    @staticmethod
    def get_service_token(realm_name, client_id, client_secret):
        """client_credentials grant for a service-account client.

        Credentials go in the form body (not the URL) and are never logged.
        """
        url = f"{settings.KEYCLOAK_URL}/realms/{realm_name}/protocol/openid-connect/token"
        data = {
            "grant_type": "client_credentials",
            "client_id": client_id,
            "client_secret": client_secret,
        }
        return requests.post(url, data=data, timeout=10)


class ServiceTokenError(Exception):
    """Token rejected. status is 401 (bad credential) or 403 (valid but not a service account)."""

    def __init__(self, status: int, reason: str):
        super().__init__(reason)
        self.status = status
        self.reason = reason


class JwksUnavailable(Exception):
    """Keycloak's signing keys could not be fetched (not the caller's fault)."""


_JWKS_TTL = 300
_JWKS_LOCK = threading.Lock()
_JWKS_CACHE: dict = {}  # realm -> {"keys": {kid: key}, "at": monotonic seconds}


def _load_jwks(realm_name):
    url = f"{settings.KEYCLOAK_URL}/realms/{realm_name}/protocol/openid-connect/certs"
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        keys = {}
        for jwk in resp.json().get("keys", []):
            if jwk.get("kid") and jwk.get("kty") == "RSA" and jwk.get("use", "sig") == "sig":
                keys[jwk["kid"]] = jwt.PyJWK(jwk).key
    except Exception as e:  # any fetch/parse failure means "cannot verify", reported as 502
        raise JwksUnavailable(type(e).__name__) from e
    _JWKS_CACHE[realm_name] = {"keys": keys, "at": time.monotonic()}
    return keys


def _signing_key(realm_name, kid):
    with _JWKS_LOCK:
        entry = _JWKS_CACHE.get(realm_name)
        fresh = entry and time.monotonic() - entry["at"] < _JWKS_TTL
        keys = entry["keys"] if fresh else _load_jwks(realm_name)
        if kid not in keys and fresh:
            keys = _load_jwks(realm_name)  # one forced refresh: the realm key may have rotated
        return keys.get(kid)


def _is_service_account(claims) -> bool:
    return str(claims.get("preferred_username", "")).startswith("service-account-")


def _verify_realm_token(realm_name, token, audience=None):
    """Verify any RS256 access token issued by this realm; return its claims.

    Signature checked against the realm JWKS, exp/iss required, issuer must be this realm.
    Raises ServiceTokenError(401) or JwksUnavailable. The token is never put in a message.
    """
    try:
        header = jwt.get_unverified_header(token)
    except jwt.PyJWTError:
        raise ServiceTokenError(401, "malformed token")
    if header.get("alg") != "RS256" or not header.get("kid"):
        raise ServiceTokenError(401, "unsupported token algorithm")
    key = _signing_key(realm_name, header["kid"])
    if key is None:
        raise ServiceTokenError(401, "unknown signing key")
    try:
        claims = jwt.decode(
            token,
            key,
            algorithms=["RS256"],
            audience=audience,
            leeway=10,
            options={"require": ["exp", "iss"], "verify_aud": audience is not None},
        )
    except jwt.ExpiredSignatureError:
        raise ServiceTokenError(401, "token expired")
    except jwt.InvalidAudienceError:
        raise ServiceTokenError(401, "audience mismatch")
    except jwt.PyJWTError:
        raise ServiceTokenError(401, "invalid token")
    if not str(claims.get("iss", "")).rstrip("/").endswith(f"/realms/{realm_name}"):
        raise ServiceTokenError(401, "issuer mismatch")
    return claims


def verify_service_token(realm_name, token, audience=None):
    """Verify a client_credentials token issued by this realm; return its claims.

    RS256 only, signature checked against the realm JWKS, exp/iss required. Raises
    ServiceTokenError(401|403) or JwksUnavailable. The token is never put in a message.
    """
    claims = _verify_realm_token(realm_name, token, audience)
    client_id = claims.get("azp") or claims.get("client_id")
    if not client_id or not _is_service_account(claims):
        raise ServiceTokenError(403, "not a service-account token")
    return claims


def verify_user_token(realm_name, token, audience=None):
    """Verify an end-user access token issued by this realm; return its claims.

    Same checks as verify_service_token, but the opposite identity test: a service-account
    token is rejected with 403, so a workload cannot stand in for the human in a dual-identity
    call (CF-3 / GRD-X2: service token in Authorization + user token in X-User-Authorization).
    """
    claims = _verify_realm_token(realm_name, token, audience)
    if _is_service_account(claims) or not claims.get("sub"):
        raise ServiceTokenError(403, "not a user token")
    return claims
